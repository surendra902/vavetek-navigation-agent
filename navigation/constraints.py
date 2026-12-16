"""Check proposed changes against the request before applying them to a session."""

import re
from collections import Counter
from pathlib import Path

from .models import Changes, Scene

NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
CASE = re.compile(r"\bcase[ _-]+([\w-]+)", re.IGNORECASE)
LIMITS = {
    "max_altitude": r"altitude|height|ceiling|fly below|stay below|no higher than",
    "max_distance": (
        r"distance|travel|length|range|path budget|flight budget"
        r"|(?:limit|cap)\s+(?:the\s+)?(?:route|path|trip|flight)"
    ),
    "clearance": r"clearance|separation|buffer|margin|away from|clear of",
}
TRIPLE = re.compile(rf"({NUMBER})\s*,\s*({NUMBER})\s*,\s*({NUMBER})")
BOX_WORD = r"\b(?:obstacles?|boxes|box|walls?)\b"
SUBJECT = re.compile(
    rf"(?P<box>{BOX_WORD})|\b(?:go|fly|navigate|travel|move|route|trip|path)\b"
)


def literal_limits(request):
    """Extract unambiguous numeric clauses, including compact units like 4m."""
    values = {}
    for field, names in LIMITS.items():
        label = rf"\b(?:{names})\b"
        # Only match the number immediately associated with the named field.
        match = re.search(
            label
            + rf"\s*(?:(?:limit|cap|budget|of|to|at|least|most|is|=|:|under|below|above|up|no more than)\s*)*({NUMBER})(?![\d.eE])",
            request,
            re.IGNORECASE,
        ) or re.search(
            rf"({NUMBER})\s*(?:m|meters?|metres?)\s+(?:(?:maximum|minimum|max|min)\s+)?{label}",
            request,
            re.IGNORECASE,
        )
        if match:
            values[field] = float(match[1])
    return values


def check_preference(scene, patch, text):
    pref = patch.get("preference", scene.preference)
    maximize_clearance = re.search(
        r"\b(?:greatest|maximum|highest|most|maximize|maximise|largest|best)\s+(?:the\s+)?(?:minimum\s+)?(?:obstacle\s+)?clearance\b",
        text,
    )
    if maximize_clearance:
        if pref != "clearance":
            raise ValueError('Set preference to "clearance"')
    elif re.search(r"\bshortest\b", text) and pref != "shortest":
        raise ValueError('Set preference to "shortest"')
    if pref != scene.preference and not maximize_clearance:
        # Mentioning a clearance constraint alone does not request a new ranking.
        evidence = {
            "clearance": (
                r"\b(?:safer|safest|widest|farthest|furthest)\b"
                r"|\b(?:prefer|prioriti[sz]e|rank by|sort by|more|greater|maximi[sz]e)\s+"
                r"(?:the\s+)?(?:obstacle\s+)?(?:clearance|separation|margin)\b"
            ),
            "shortest": r"short|least distance|fastest|quickest|(?:minimi[sz]e|reduce|less|minimum)\s+(?:the\s+)?(?:travel\s+)?(?:distance|length)",
        }
        if not re.search(evidence[pref], text):
            raise ValueError("Preserve the previous ranking preference")


def apply_changes(scene: Scene, changes: Changes, request: str, folder: Path) -> Scene:
    """Only update grounded fields. Reject inconsistent calls for a bounded retry."""
    patch = changes.model_dump(exclude_none=True)
    text = request.lower()
    check_preference(scene, patch, text)
    values = literal_limits(text)
    for field, value in values.items():
        if value != patch.get(field, getattr(scene, field)):
            raise ValueError(f"Set {field} to the specified value {value}")
    for field in LIMITS:
        if field not in values and patch.get(field, getattr(scene, field)) != getattr(
            scene, field
        ):
            raise ValueError(f"Unrequested {field}. Preserve the existing value")

    box_words = re.search(BOX_WORD, text)
    corners = []
    endpoints = {}
    previous = 0
    describing_box = False
    for match in TRIPLE.finditer(text):
        point = tuple(map(float, match.groups()))
        # "from ... to ..." follows the local subject. A later mention of
        # obstacles must not turn the trip endpoints into box corners.
        prefix = text[previous : match.start()]
        previous = match.end()
        for subject in SUBJECT.finditer(prefix):
            describing_box = subject.lastgroup == "box"
        label = re.search(
            r"\b(start|origin|goal|destination|target|end|from|to)\b"
            r"(?:\s+(?:point|position|coordinates?|is|at|to))?\s*[:=]?\s*[\[(]?\s*$",
            prefix,
        )
        if label and (not describing_box or label[1] not in ("from", "to")):
            key = "start" if label[1] in ("start", "from", "origin") else "goal"
            if key in endpoints and endpoints[key] != point:
                raise ValueError(f"Ambiguous {key} coordinates")
            endpoints[key] = point
        else:
            corners.append(point)
    for key in ("start", "goal"):
        current = getattr(scene, key)
        if patch.get(key, current) != endpoints.get(key, current):
            raise ValueError(f"Use only the requested {key} coordinates")

    case = patch.pop("obstacle_case", None)
    ref = CASE.search(text)
    if ref and box_words and not case:
        raise ValueError("Supply obstacle_case using the referenced case identifier")
    if case:
        if not ref or case.lower() != ref[1] or "obstacles" in patch:
            raise ValueError(
                "Use only the requested obstacle_case, without invented boxes"
            )
        patch["obstacles"] = Scene.read(folder / f"case_{case.lower()}.json").obstacles

    # "Replace all obstacles with a new box" explicitly replaces the set.
    replacing = re.search(
        rf"\breplace\s+(?:(?:all|the|existing|current)\s+)*{BOX_WORD}", text
    )
    adding = (
        box_words
        and not replacing
        and re.search(
            rf"\b(?:add|append|additional|appears?|appeared|new\s+{BOX_WORD}(?! set))\b",
            text,
        )
    )
    clearing = re.search(
        r"\b(?:remove all|clear all|delete all|no|without)\s+(?:the\s+)?(?:obstacles|boxes|walls)\b",
        text,
    )
    if adding and not patch.get("obstacles"):
        raise ValueError("Include the requested obstacle coordinates")
    if clearing and patch.get("obstacles") != []:
        raise ValueError("Supply an empty obstacles list")
    if not case and ("obstacles" in patch or (box_words and corners)):
        if not box_words or (not patch.get("obstacles") and not clearing):
            raise ValueError("Provide the full requested obstacle list")
        expected = Counter(zip(corners[::2], corners[1::2]))
        supplied = Counter((box["min"], box["max"]) for box in patch["obstacles"])
        if len(corners) % 2 or expected != supplied:
            raise ValueError("Include each requested box with both corners in order")
    if adding:
        patch["obstacles"] = [*scene.obstacles, *patch["obstacles"]]
    return Scene.model_validate({**scene.model_dump(), **patch})
