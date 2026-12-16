"""Bounded model decisions with deterministic validation and status handling."""

from http.client import HTTPException
from urllib.error import HTTPError

from pydantic import ValidationError

from .constraints import apply_changes
from .geometry import infeasibility, no_distinct_alternative, validate
from .llm import TOOLS, Call, Chat, messages
from .planner import generate
from .ranking import ordered, select, separation_check

MAX_ATTEMPTS = 12
MAX_RETRIES = 3


class ToolFailure(Exception):
    pass


def recommendation(routes, preference):
    r = routes[0]
    clearance = r["min_clearance_m"]
    clearance_text = (
        f"{clearance:.3f} m minimum clearance"
        if clearance is not None
        else "no obstacles"
    )
    criterion = (
        "shortest length" if preference == "shortest" else "greatest minimum clearance"
    )
    return (
        f"Recommend rank 1 by {criterion} among selected routes "
        f"({r['length_m']:.3f} m long, {clearance_text})."
    )


class Agent:
    def __init__(self, chat, log, generator=generate):
        self.chat, self.log, self.generator = chat, log, generator
        self.attempts = 0
        self.history = []

    def decide(self, request, scene, folder, available, feedback):
        error = None
        for retry in range(MAX_RETRIES + 1):
            model = (
                self.chat.model_for(retry) if isinstance(self.chat, Chat) else "stub"
            )
            self.log("model_call", model=model, available=available, retry=retry)
            try:
                conversation = messages(request, scene, available, feedback, error)
                if isinstance(self.chat, Chat):
                    text = self.chat(conversation, retry=retry)
                else:
                    text = self.chat(conversation)
                call = Call.model_validate_json(text)
                if call.tool not in available:
                    raise ValueError("Select one of the available tool names")
                if feedback and call.changes.model_dump(exclude_none=True):
                    raise ValueError("Do not change constraints during a retry")
                updated = (
                    scene
                    if feedback
                    else apply_changes(scene, call.changes, request, folder)
                )
                self.log(
                    "decision",
                    tool=call.tool,
                    changes=call.changes.model_dump(exclude_none=True),
                )
                return call.tool, updated
            except FileNotFoundError:
                raise
            except HTTPError as exc:
                error = f"Model endpoint returned HTTP {exc.code}"
                if exc.code in (401, 403):
                    self.log("failure", source="model", reason=error)
                    raise ToolFailure(error) from exc
            except ValidationError:
                error = "Return a JSON tool call with valid fields, types and limits"
            except ValueError as exc:
                error = str(exc) if type(exc) is ValueError else "Invalid JSON response"
            except (
                OSError,
                HTTPException,
                RuntimeError,
                KeyError,
                IndexError,
                TypeError,
                AttributeError,
            ) as exc:
                error = f"Model request failed ({type(exc).__name__})"
            self.log(
                "retry" if retry < MAX_RETRIES else "failure",
                source="model",
                reason=error,
            )
        raise ToolFailure(error)

    def batch(self, scene, tool, refinement):
        for retry in range(MAX_RETRIES + 1):
            self.attempts += 1
            self.log(
                "tool_call",
                tool=tool,
                attempt=self.attempts,
                retry=retry,
                refinement=refinement,
            )
            try:
                return self.generator(scene, tool, refinement)
            except (OSError, RuntimeError, ValueError) as exc:
                can_retry = retry < MAX_RETRIES and self.attempts < MAX_ATTEMPTS
                self.log(
                    "retry" if can_retry else "failure",
                    source=tool,
                    reason=type(exc).__name__,
                )
                if not can_retry:
                    raise ToolFailure(f"{tool} failed after {retry} retries") from exc

    def plan(self, scene, request, folder):
        pool, used, selected = {}, [], []
        compare = separation_check()
        feedback = None
        while self.attempts < MAX_ATTEMPTS:
            # Straight and corridor batches are deterministic. Only the roadmap
            # has successively denser variants, so do not repeat identical work.
            available = [t for t in TOOLS if t not in used or t == "roadmap"]
            if used and used[-1] == "roadmap" and len(available) > 1:
                available.remove("roadmap")
            tool, scene = self.decide(request, scene, folder, available, feedback)
            if not feedback:
                self.log("constraints", scene=scene.model_dump())
                proof = infeasibility(scene)
                if proof:
                    return scene, {
                        "status": "infeasible",
                        "routes": [],
                        "shortfall": {"kind": "proven", "reason": proof},
                    }
            candidates = self.batch(scene, tool, used.count("roadmap"))
            used.append(tool)
            rejected = 0
            previous_size = len(pool)
            for points in candidates:
                route, reason = validate(points, scene)
                record = {
                    "attempt": self.attempts,
                    "waypoints": points,
                    "valid": bool(route),
                    "reason": reason,
                }
                self.history.append(record)
                self.log("validation", **record)
                if route:
                    pool[points] = route
                else:
                    rejected += 1
            shortfall_proof = no_distinct_alternative(scene) if pool else None
            if shortfall_proof:
                selected = ordered(pool.values(), scene.preference)[:1]
            elif len(pool) != previous_size:
                selected = select(pool.values(), scene.preference, compare)
            feedback = (
                f"{tool}: {len(candidates)} candidates, {rejected} rejected, "
                f"{len(selected)} distinct valid routes in total"
            )
            self.log("summary", outcome=feedback)
            if len(selected) == 3 or shortfall_proof:
                break
            if self.attempts < MAX_ATTEMPTS:
                self.log("retry", source="planner", reason=feedback)
        routes = [r.output(rank) for rank, r in enumerate(selected, 1)]
        result = {"routes": routes}
        if routes:
            result.update(
                recommended_rank=1,
                recommendation=recommendation(routes, scene.preference),
            )
        if len(routes) == 3:
            result["status"] = "ok"
        else:
            result["status"] = "partial" if routes else "not_found"
            result["shortfall"] = {
                "kind": "proven" if shortfall_proof else "budget_exhausted",
                "reason": shortfall_proof
                or f"After {self.attempts} attempts, {len(routes)} distinct routes found.",
            }
        return scene, result
