"""One-request CLI for the navigation agent."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

from jsonschema import Draft202012Validator
from pydantic import ValidationError

from navigation.agent import Agent, ToolFailure
from navigation.llm import Chat
from navigation.models import Scene

ROOT = Path(__file__).resolve().parent
SCHEMA = Draft202012Validator(
    json.loads((ROOT / "schema/result.schema.json").read_text())
)


def write_json(path, value):
    text = json.dumps(value, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as tmp:
        tmp.write(text)
    try:
        Path(tmp.name).replace(path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def execute(scene_path, request, out, session=None, *, chat=None, logs=Path("logs")):
    agent = None
    log_path = logs / f"{out.stem}.jsonl"

    def log(event, **data):
        stream.write(json.dumps({"event": event, **data}, allow_nan=False) + "\n")

    try:
        logs.mkdir(exist_ok=True, parents=True)
        if not request.strip():
            raise ValueError("Empty request")
        scene = Scene.read(scene_path)
        if session and session.exists():
            saved = json.loads(session.read_text(encoding="utf-8"))
            scene = Scene.model_validate_json(json.dumps(saved["scene"]))
        if chat is None:
            chat = Chat()
        with log_path.open("a", encoding="utf-8", buffering=1) as stream:
            log(
                "request",
                provider=getattr(chat, "provider", "test"),
                model=getattr(chat, "model", "stub"),
            )
            agent = Agent(chat, log)
            scene, result = agent.plan(scene, request, scene_path.parent)
        result.update(attempts=agent.attempts, preference=scene.preference)
        result = json.loads(json.dumps(result, allow_nan=False))
        SCHEMA.validate(result)
        # Do not advance the session for a request whose result cannot be saved.
        write_json(out, result)
        if session:
            write_json(session, {"scene": scene.model_dump(), "history": agent.history})
    except Exception as exc:  # noqa: BLE001 - CLI contract requires a structured failure result.
        if isinstance(exc, ValidationError):
            bad = exc.errors(include_input=False)[0]
            detail = f"Invalid input at {bad['loc']}: {bad['msg']}"
        elif isinstance(exc, (ToolFailure, FileNotFoundError, ValueError, KeyError)):
            detail = str(exc) or type(exc).__name__
        else:
            detail = f"Request failed ({type(exc).__name__})"
        result = {
            "status": "error",
            "routes": [],
            "attempts": agent.attempts if agent else 0,
            "error": {"type": type(exc).__name__, "message": detail},
        }
        SCHEMA.validate(result)
        write_json(out, result)
    try:
        with log_path.open("a", encoding="utf-8") as stream:
            if result["status"] == "error":
                log("error", **result["error"])
                return result
            log(
                "result",
                status=result["status"],
                attempts=agent.attempts,
                decision=result.get("recommendation") or result.get("shortfall"),
            )
    except OSError:
        print("Could not append the final log event", file=sys.stderr)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--request", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--session", type=Path)
    args = parser.parse_args()
    files = [p.resolve() for p in (args.scene, args.out, args.session) if p]
    if len(set(files)) != len(files):
        parser.error("Scene, output and session must be separate files")
    try:
        result = execute(args.scene, args.request, args.out, args.session)
    except OSError as exc:
        print(f"Could not write result: {exc}", file=sys.stderr)
        return 1
    print(f"{args.out}: {result['status']} ({result['attempts']} attempts)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
