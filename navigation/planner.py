"""Deterministic candidate generators. None can certify its own output."""

from itertools import pairwise, product
from math import dist, hypot

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from .geometry import EPS, inside, segment_clearance
from .models import Path3D, Scene


def turn_offset(run, rise, radius):
    """Move the turn toward the box until the approach grazes its rounded corner."""
    if run <= radius or rise == 0:
        return radius
    # At offset d the line-to-corner distance is
    # (radius * (run - d) + rise * d) / hypot(run - d, rise).
    # Bisect on the safe side. Full 3D validation still checks every obstacle.
    low, high = 0.0, radius
    for _ in range(14):
        d = (low + high) / 2
        along = run - d
        if radius * along + rise * d >= radius * hypot(along, rise):
            high = d
        else:
            low = d
    return high


def corridors(s: Scene, wide: bool):
    """Try side passages on each transverse axis, including exact contact planes."""
    a, b = s.start, s.goal
    yield a, b
    main = max(range(3), key=lambda i: abs(a[i] - b[i]))
    if a[main] > b[main]:
        a, b = b, a
    lo, hi = s.bounds.min, (*s.bounds.max[:2], s.ceiling)
    # In thin rooms only a diagonal across the two transverse axes may
    # provide enough separation. Try opposite edges and a change of edge.
    widths = [hi[i] - lo[i] for i in range(3) if i != main]
    if max(widths) < 1.5 <= hypot(*widths):

        def edge(corner, x):
            return tuple(x if i == main else corner[i] for i in range(3))

        mid = (a[main] + b[main]) / 2
        for first, last in product((lo, hi), repeat=2):
            cross = () if first == last else (edge(first, mid), edge(last, mid))
            path = (a, edge(first, a[main]), *cross, edge(last, b[main]), b)
            yield path if a == s.start else path[::-1]
    relevant = [
        box
        for box in s.obstacles
        if box.min[main] <= b[main] + s.clearance
        and box.max[main] >= a[main] - s.clearance
    ]
    margins = {s.clearance}
    if wide and s.obstacles:
        upper = min(segment_clearance(p, p, s) for p in (a, b))
        margins.update([upper, (upper + s.clearance) / 2])
    for axis in range(3):
        if axis == main:
            continue
        for margin in sorted(margins):
            levels = {lo[axis], hi[axis]}
            edges = {lo[axis], hi[axis]}
            for box in relevant:
                edges.update([box.min[axis], box.max[axis]])
                levels.update([box.min[axis] - margin, box.max[axis] + margin])
            edges = sorted(edges)
            levels.update((x + y) / 2 for x, y in pairwise(edges))
            left = min((o.min[main] - margin for o in relevant), default=a[main])
            right = max((o.max[main] + margin for o in relevant), default=b[main])
            left, right = max(a[main], left), min(b[main], right)
            for level in sorted(levels):
                if not lo[axis] <= level <= hi[axis]:
                    continue
                turns = {(left, right), (a[main], b[main])}
                if relevant and margin == s.clearance and margin > 0:
                    near, far = left + margin, right - margin
                    x = near - turn_offset(near - a[main], abs(level - a[axis]), margin)
                    y = far + turn_offset(b[main] - far, abs(level - b[axis]), margin)
                    if x <= y:
                        turns.add((x, y))
                for x, y in sorted(turns):
                    p, q = list(a), list(b)
                    p[axis] = q[axis] = level
                    p[main], q[main] = x, y
                    path = (a, tuple(p), tuple(q), b)
                    path = (a, *(p for p in path[1:3] if p != a and p != b), b)
                    yield path if a == s.start else path[::-1]


def roadmap(s: Scene, refinement: int):
    """Visibility graph over offset corners and progressively denser Halton points."""
    from scipy.stats import qmc

    low, high = np.array(s.bounds.min), np.array((*s.bounds.max[:2], s.ceiling))
    n = 72 + 32 * refinement
    samples = qmc.Halton(3, scramble=False).random(n)
    nodes = dict.fromkeys([s.start, s.goal])
    for box in s.obstacles:
        for p in product(
            *[(x - s.clearance, y + s.clearance) for x, y in zip(box.min, box.max)]
        ):
            if inside(p, s):
                nodes[p] = None
    for p in low + samples * (high - low):
        nodes[tuple(map(float, p))] = None
    nodes = [p for p in nodes if segment_clearance(p, p, s) + EPS >= s.clearance]
    if s.start == s.goal or len(nodes) < 2:
        return
    # Connect local neighbors and both endpoints, checking edges continuously.
    tree = cKDTree(nodes)
    edges = {}
    for i, p in enumerate(nodes):
        neighbors = tree.query(p, k=min(14, len(nodes)))[1]
        for j in set(map(int, neighbors)) | {0, 1}:
            key = min(i, j), max(i, j)
            if i != j and key not in edges:
                edges[key] = (
                    dist(p, nodes[j])
                    if segment_clearance(p, nodes[j], s) + EPS >= s.clearance
                    else 0
                )
    pairs = [(i, j, cost) for (i, j), cost in edges.items() if cost]
    if not pairs:
        return
    rows, cols, costs = zip(*pairs)
    graph = csr_matrix((costs, (rows, cols)), shape=(len(nodes), len(nodes)))
    distances, previous = dijkstra(
        graph, directed=False, indices=[0, 1], return_predecessors=True
    )

    def backtrack(root, k):
        path = [k]
        while k != root:
            k = int(previous[root, k])
            path.append(k)
        return path

    totals = distances.sum(axis=0)
    for k in np.argsort(totals):
        if totals[k] > s.max_distance + EPS:
            break
        path = backtrack(0, k)[::-1] + backtrack(1, k)[1:]
        if len(set(path)) == len(path):
            yield tuple(nodes[i] for i in path)


def generate(s: Scene, tool: str, refinement: int) -> list[Path3D]:
    if tool == "direct":
        return [(s.start, s.goal)]
    if tool == "roadmap":
        paths = list(roadmap(s, refinement))
        if refinement == 0:
            # Include exact-contact corridors that a sampled graph can miss.
            paths.extend(corridors(s, wide=s.preference == "clearance"))
        return list(dict.fromkeys(paths))
    if tool in ("corridors", "widest"):
        return list(
            dict.fromkeys(
                corridors(s, wide=tool == "widest" or s.preference == "clearance")
            )
        )
    raise ValueError("Unknown planning tool")
