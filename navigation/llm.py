"""JSON tool-call protocol shared by Ollama and OpenAI-compatible chat endpoints."""

import json
import os
import re
from urllib.request import Request, urlopen

from pydantic import Field

from .constraints import CASE, literal_limits
from .models import Changes, Model

LIGHTNING = "nvidia/nemotron-3.5-lightning:free"
SUPER_VL = "nvidia/nemotron-3.5-super-vl:free"

TOOLS = {
    "direct": "test only the straight line, useful for open space",
    "corridors": "search short routes around or above box obstacles",
    "widest": "maximize obstacle clearance using wider corridors",
    "roadmap": "search complex detours with a 3D visibility graph",
}


class Call(Model):
    tool: str
    changes: Changes = Field(default_factory=Changes)


def messages(request, scene, available, feedback, error):
    tools = {k: TOOLS[k] for k in available}
    system = (
        "You are a navigation agent. Choose one available tool. Return only a JSON object "
        'with keys "tool" (one tool name) and "changes" (object). Never generate waypoints. '
        "Available tools: " + json.dumps(tools) + ". "
    )
    if not feedback:
        system += (
            "Extract ONLY explicit changes in the user request. Omit all unchanged fields. "
            'Allowed changes: preference ("shortest" or "clearance" for greatest clearance), '
            "max_altitude (altitude limit), max_distance (travel limit), clearance (minimum in metres), "
            "obstacle_case (referenced case identifier only), "
            "obstacles (array of boxes with min and max triples), start or goal (xyz triple). "
            "Use numbers without units. Empty changes is {}. "
        )
    else:
        system += 'Constraints already applied. Always use "changes": {}. '
    state = {
        "preference": scene.preference,
        "number_of_boxes": len(scene.obstacles),
        "max_altitude": scene.max_altitude,
        "max_distance": scene.max_distance,
        "clearance": scene.clearance,
    }
    user = f"Current state: {json.dumps(state)}\nRequest: {request}"
    if feedback:
        user += f"\nLast planning outcome: {feedback}. Choose a new available tool."
    elif "obstacle" in request.lower() and (case := CASE.search(request)):
        required = {"obstacle_case": case[1], **literal_limits(request)}
        user += "\nRequired fields inside changes: " + json.dumps(required)
        user += "\nNever output obstacle coordinates for a named case."
    if error:
        user += f"\nCorrect the last tool call: {error}"
    user += '\nOutput JSON with keys "tool" and "changes".'
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


class Chat:
    def __init__(self):
        self.provider = os.getenv("LLM_PROVIDER", "openrouter").strip().lower()
        self.fallback = None
        if self.provider == "openrouter":
            self.url = "https://openrouter.ai/api/v1/chat/completions"
            self.model = os.getenv("OPENROUTER_MODEL", LIGHTNING)
            self.fallback = os.getenv("OPENROUTER_FALLBACK_MODEL", SUPER_VL)
            if not os.getenv("OPENROUTER_API_KEY", "").strip():
                raise ValueError("Set OPENROUTER_API_KEY in the process environment")
            if not self.fallback:
                raise ValueError("Specify an OpenRouter fallback model")
        elif self.provider == "ollama":
            self.url = (
                os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
                + "/api/chat"
            )
            self.model = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
        elif self.provider == "openai":
            self.url = os.environ["OPENAI_BASE_URL"].rstrip("/") + "/chat/completions"
            self.model = os.environ["OPENAI_MODEL"]
        else:
            raise ValueError("LLM_PROVIDER must be openrouter, ollama or openai")
        if not self.model or not self.url.startswith(("http://", "https://")):
            raise ValueError("Check model and endpoint settings")

    def model_for(self, retry):
        return self.fallback if retry and self.fallback else self.model

    def __call__(self, conversation, *, retry=0):
        body = {
            "model": self.model_for(retry),
            "messages": conversation,
            "stream": False,
        }
        headers = {"Content-Type": "application/json"}
        if self.provider == "openrouter":
            body["provider"] = {"sort": "latency"}
            if body["model"] in (LIGHTNING, SUPER_VL):
                # These models only need to return a short JSON tool decision.
                body["reasoning"] = {"enabled": False}
        if self.provider == "ollama":
            body.update(format="json", options={"temperature": 0})
        else:
            body["temperature"] = 0
            key_env = (
                "OPENROUTER_API_KEY"
                if self.provider == "openrouter"
                else "OPENAI_API_KEY"
            )
            if key := os.getenv(key_env, "").strip():
                headers["Authorization"] = f"Bearer {key}"
        # HTTP value errors can include header contents. Never echo these to
        # model feedback, result files or event logs.
        try:
            req = Request(self.url, data=json.dumps(body).encode(), headers=headers)
            with urlopen(req, timeout=90) as response:
                data = json.load(response)
        except ValueError as exc:
            raise RuntimeError("Invalid HTTP request or JSON response") from exc
        msg = (
            data["message"]
            if self.provider == "ollama"
            else data["choices"][0]["message"]
        )
        return re.sub(r"^```(?:json)?\s*|\s*```$", "", msg["content"].strip())
