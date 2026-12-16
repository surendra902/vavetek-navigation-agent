"""Continuous segment checks, independent of the route generator."""

import itertools
from dataclasses import dataclass
from math import dist, hypot, inf, isfinite, sqrt

from .models import Box, Path3D, Point, Scene

EPS = 1e-6


def point_distance_sq(p: Point, box: Box) -> float:
    return sum(max(lo - x, 0, x - hi) ** 2 for x, lo, hi in zip(p, box.min, box.max))


def segment_distance_sq(a: Point, b: Point, box: Box) -> float:
    """Minimize the piecewise quadratic squared distance on t in [0, 1]."""
    v = tuple(y - x for x, y in zip(a, b))
    cuts = {0.0, 1.0}
    for x, d, lo, hi in zip(a, v, box.min, box.max):
        if d:
            cuts.update(t for t in ((lo - x) / d, (hi - x) / d) if 0 < t < 1)
    cuts = sorted(cuts)
    best = inf
    for left, right in itertools.pairwise(cuts):
        mid = (left + right) / 2
        # In this interval the nearest face on each exterior axis is fixed.
        linear = quadratic = 0.0
        for x, d, lo, hi in zip(a, v, box.min, box.max):
            value = x + mid * d
            if value < lo or value > hi:
                face = lo if value < lo else hi
                linear += (x - face) * d
                quadratic += d * d
        t = max(left, min(right, -linear / quadratic)) if quadratic else mid
        p = tuple(x + t * d for x, d in zip(a, v))
        best = min(best, point_distance_sq(p, box))
        if best == 0:
            break
    return best


def inside(p: Point, scene: Scene) -> bool:
    return (
        len(p) == 3
        and all(
            isfinite(x) and lo - EPS <= x <= hi + EPS
            for x, lo, hi in zip(p, scene.bounds.min, scene.bounds.max)
        )
        and p[2] <= scene.max_altitude + EPS
    )


def segment_clearance(a: Point, b: Point, scene: Scene) -> float:
    closest = inf
    for box in scene.obstacles:
        # A gap on even one axis bounds the full Euclidean distance from below.
        if closest < inf and any(
            (x < lo - closest and y < lo - closest)
            or (x > hi + closest and y > hi + closest)
            for x, y, lo, hi in zip(a, b, box.min, box.max)
        ):
            continue
        closest = min(closest, sqrt(segment_distance_sq(a, b, box)))
        if closest == 0:
            break
    return closest


@dataclass(frozen=True)
class Route:
    points: Path3D
    length: float
    clearance: float

    def output(self, rank: int) -> dict:
        return {
            "rank": rank,
            "waypoints": self.points,
            "length_m": round(self.length, 3),
            "min_clearance_m": round(self.clearance, 3)
            if isfinite(self.clearance)
            else None,
        }


def validate(points: Path3D, scene: Scene) -> tuple[Route | None, str]:
    if not 2 <= len(points) <= 30:
        return None, "waypoint count outside 2..30"
    if points[0] != scene.start or points[-1] != scene.goal:
        return None, "wrong endpoints"
    # Both bounds and altitude define convex sets, so checking their endpoints suffices.
    if not all(inside(p, scene) for p in points):
        return None, "outside bounds or altitude"
    length, clearance = 0.0, inf
    for i, (a, b) in enumerate(itertools.pairwise(points)):
        length += dist(a, b)
        clearance = min(clearance, segment_clearance(a, b, scene))
        if clearance + EPS < scene.clearance:
            return None, f"segment {i} violates clearance ({clearance:.6g} m)"
    if length > scene.max_distance + EPS:
        return None, "distance budget exceeded"
    return Route(points, length, clearance), "valid"


def infeasibility(scene: Scene) -> str | None:
    for label, p in (("start", scene.start), ("goal", scene.goal)):
        if not inside(p, scene):
            return f"{label} exceeds bounds or altitude"
        if segment_clearance(p, p, scene) + EPS < scene.clearance:
            return f"{label} violates required clearance"
    if dist(scene.start, scene.goal) > scene.max_distance + EPS:
        return "Straight-line lower bound exceeds maximum distance"
    # A convex distance function on a rectangular cross-section attains a
    # maximum at a corner. Prove that even this maximum is too small.
    low = scene.bounds.min
    high = (*scene.bounds.max[:2], scene.ceiling)
    for index, box in enumerate(scene.obstacles):
        for axis in range(3):
            a, b = sorted((scene.start[axis], scene.goal[axis]))
            left, right = max(a, box.min[axis]), min(b, box.max[axis])
            if left > right:
                continue
            far_sq = sum(
                max(0, box.min[j] - low[j] + EPS, high[j] - box.max[j] + EPS) ** 2
                for j in range(3)
                if j != axis
            )
            if sqrt(far_sq) + EPS < scene.clearance:
                return (
                    f"Every route must cross {'xyz'[axis]}={(left + right) / 2:g} m. "
                    f"Obstacle {box.id or index} blocks the entire allowed cross-section "
                    f"at {scene.clearance:g} m required clearance."
                )
    return None


def no_distinct_alternative(scene: Scene) -> str | None:
    # Every point is within half the total length of one shared endpoint.
    if (scene.max_distance + EPS) / 2 < 1.5:
        return "Every point must be less than 1.5 m from a shared endpoint."
    # Within a length budget L, all points lie in the ellipsoid with foci at
    # the endpoints. Its minor diameter bounds separation at matching projections.
    length = scene.max_distance + EPS
    chord = dist(scene.start, scene.goal)
    if 0 <= (length - chord) * (length + chord) < (1.5 - 0.01 - EPS) ** 2:
        return "The length budget keeps every route within 1.5 m of every other sampled path."
    high = (*scene.bounds.max[:2], scene.ceiling)
    if dist(scene.bounds.min, high) + 4 * EPS < 1.5:
        return "The allowed region has diameter below 1.5 m."
    # Along each axis every route covers at least the interval between the
    # shared endpoints. Match a point on the other path at its coordinate
    # clamped to that interval. Its nearest arc-length sample is <= 1 cm away.
    low = scene.bounds.min
    for axis in range(3):
        start, end = sorted((scene.start[axis], scene.goal[axis]))
        extents = [hi - lo + 2 * EPS for lo, hi in zip(low, high)]
        extents[axis] = max(0, start - low[axis], high[axis] - end) + EPS
        bound = hypot(*extents) + 0.01
        if bound < 1.5 - EPS:
            return (
                f"Matching positions along {'xyz'[axis]} bounds sampled "
                f"route separation by {bound:.6f} m, below 1.5 m."
            )
    return None
