# 3D navigation agent

Give the program a map and a request such as **“Find three routes and recommend the shortest.”** It plans paths for a simulated drone, checks them against the map, and saves up to three different routes in a file. Rank 1 is the recommendation.

We built this as a Python command-line program. The drone is a single point moving along straight lines in a virtual space. The program produces coordinates and measurements. It has no connection to physical flight controls.

**Start here**

- [See how a route works](#1-follow-one-route) using the saved example. No installation or API key needed.
- [Run the tests](#2-set-up-python-and-test-the-project) to check the project on your computer.
- [Plan a new route](#3-plan-your-first-route) with OpenRouter or [choose another provider](#8-switch-model-providers).
- [Explore the code](#7-where-the-code-lives) to see how we built it.

## 1. Follow one route

Open [the case A map](datasets/case_a.json) and [its saved answer](results/result_A.json) side by side. Both files use **JSON**, a text format that stores named values and lists.

A **scene** is the map plus its rules. A position is written as `[x, y, z]`. The first two numbers locate the drone on the floor plan. The third is its height. All measurements are in metres.

| Field in the map | Case A | Meaning |
|---|---|---|
| `id` | `A` | Name of the scene |
| `bounds` | `[0, 0, 0]` to `[10, 10, 10]` | Opposite corners of the allowed space |
| `start` and `goal` | `[1, 5, 2]` to `[9, 5, 2]` | Where the journey begins and ends |
| `obstacles` | Box O1 from `[4, 3, 0]` to `[6, 7, 5]` | Each box is described by its minimum and maximum corners |
| `max_altitude` | 9 m | Highest permitted position |
| `max_distance` | 30 m | Total length allowed for the whole trip |
| `clearance` | 0.5 m | Closest the drone may come to a box |
| `preference` | `shortest` | How to choose the recommended route |

### Why the direct path fails

The straight trip is 8 m long. Both endpoints are clear, but halfway through, the drone reaches `[5, 5, 2]`. That point is **inside O1**. Checking only the endpoints would miss the collision.

The recommended route turns twice to pass around the box. Each position where a segment starts or ends is called a **waypoint**.

```text
Top view of case A at z = 2 m, drawn approximately

                   +-----------+
                   |           |
 Start o · · · · · |    O1     | · · · · · o Goal    blocked direct path
        \          |           |          /
         \         +-----------+         /
          \                             /
           o---------------------------o            detour at y = 2.5 m
       [3.810, 2.5, 2]          [6.190, 2.5, 2]  (rounded)
```

Here is the first route from the saved result, formatted for readability.

```json
{
  "rank": 1,
  "waypoints": [[1, 5, 2], [3.80975341796875, 2.5, 2], [6.19024658203125, 2.5, 2], [9, 5, 2]],
  "length_m": 9.902,
  "min_clearance_m": 0.5
}
```

You can check both measurements by hand.

- **Length.** Each diagonal moves about 2.80975 m along x and 2.5 m along y. Its length is `√(2.80975² + 2.5²)`, about 3.76095 m. The middle segment measures about 2.38049 m. Adding the two diagonals and the middle segment gives **9.902 m** after rounding.
- **Clearance.** The nearest face of the box is at `y = 3`. The middle segment runs at `y = 2.5`. The gap is **0.5 m**, exactly the allowed minimum.

The second route goes around the opposite side and ties the first on length, clearance and waypoint count. Rank 1 wins because its first turn has the smaller y coordinate. The third route goes over the box.

## 2. Set up Python and test the project

Use **Python 3.10 or newer**. The commands below are for Windows PowerShell. Extract the ZIP first, open the folder containing `run.py`, then open PowerShell in that folder.

```powershell
python --version
Get-Item .\run.py
```

If both commands work, create a virtual environment. This gives the project its own copy of the Python packages it needs.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The installation needs access to the packages. After installation, run all tests offline with one command.

```powershell
python -m pytest -q
```

The reviewed version passed **81 tests**. The tests use a **stub**, a small substitute that returns prepared model responses. This lets us repeat the same decisions and failures without calling an online model. To check just the four saved result files, run `python -m pytest -q tests/test_results.py`.

If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` in place of `python` in the installation, test and run commands. There is no need to change your system execution policy.

## 3. Plan your first route

A new request needs a live language model. The default provider is OpenRouter. Both default models use free endpoints. The program asks OpenRouter to prioritize low-latency providers and disable extra reasoning for the two default models. It sends your request, a summary of the current planning settings and any retry feedback to the provider.

### Connect to OpenRouter

In the same PowerShell window, run the following commands. Enter your own OpenRouter key in the password field when prompted. The key stays in the current process environment. Keep it out of source files, logs and the ZIP.

```powershell
$env:LLM_PROVIDER = "openrouter"
$env:OPENROUTER_API_KEY = (Get-Credential -UserName OpenRouter -Message "Enter the OpenRouter API key as the password").GetNetworkCredential().Password
```

The program reads environment variables directly. [`.env.example`](.env.example) lists their names and defaults. Copying it to `.env` alone will not load the settings. Repeat the setup when opening a new terminal.

### Send a request and read the result

```powershell
python run.py --scene datasets/case_a.json --request "Find three routes and recommend the shortest." --out result.json
Get-Content -Raw .\result.json
```

| Argument | What it tells the program |
|---|---|
| `--scene` | Which map to load |
| `--request` | What you want, in ordinary language |
| `--out` | Where to save the answer. An existing file at that path is replaced. |
| `--session` | Optional file for remembering settings between requests |

Read `status` first. If the answer contains routes, look at `recommendation` and the entry with `rank` equal to 1. To see just the measurements in PowerShell, run the following.

```powershell
$result = Get-Content -Raw .\result.json | ConvertFrom-Json
$result.status
$result.recommendation
$result.routes | Format-Table rank, length_m, min_clearance_m
```

| Status | What happened |
|---|---|
| `ok` | Three distinct valid routes were found. |
| `partial` | One or two routes were found. Read `shortfall.reason` to see why the search stopped. |
| `infeasible` | A geometric proof shows that no route can satisfy the rules. |
| `not_found` | The search used 12 attempts without finding a route. A route might still exist. |
| `error` | Read `error.message` for an input, configuration or tool problem. |

The command exits with code 0 whenever it writes an answer, even for `error` or `infeasible`. A missing argument or an unwritable output path can produce a nonzero exit code.

## 4. See how the AI and Python work together

A **large language model (LLM)** reads the request and chooses a **tool**, which is a Python function that performs a specific planning task. Python calculates the actual coordinates and distances. This division lets us check every route independently.

For example, when the user says “Use case B obstacles and limit altitude to 4 m,” the [recorded decision](logs/sample_B.jsonl) contains these instructions.

```json
{
  "tool": "corridors",
  "changes": {"max_altitude": 4, "obstacle_case": "B"}
}
```

The program checks explicit instructions against the proposed changes. For example, `altitude 4 m` only sets the altitude. A reply that also sets clearance to 4 m is rejected. If all retries fail, the previous session stays unchanged. It reads the box coordinates from [case B](datasets/case_b.json) and keeps the other saved settings. A model response that tries to supply route waypoints fails the tool-call checks.

```mermaid
flowchart TD
    A[Read the map, request and optional session] --> B[Model chooses a tool and proposes changes]
    B --> C[Python checks changes and updates the rules]
    C --> D{Can Python prove the trip impossible?}
    D -- Yes --> H[Write the result and reason]
    D -- No --> E[Generate candidate paths]
    E --> F[Check every segment and measure each path]
    F --> G[Select distinct routes and rank them]
    G -- More routes needed and attempts remain --> I[Model chooses a strategy using feedback]
    I --> E
    G -- Finished --> H
```

### How we find possible paths

A **candidate** is a path that still needs checking. One tool call can produce many candidates.

| Tool | What it tries |
|---|---|
| `direct` | Connect the start and goal with one straight segment. |
| `corridors` | Try paths along the sides of boxes, through gaps or above obstacles. |
| `widest` | Try additional paths farther from obstacles to increase clearance. |
| `roadmap` | Place points around corners and throughout the space. Connect nearby points when the segment is clear. Search this network for routes using Dijkstra’s shortest-path algorithm. Later calls add more points. |

In [case A’s log](logs/sample_A.jsonl), one call to `roadmap` produced 99 candidates. Eight failed validation, including the straight path. The program selected three distinct routes from the 91 that passed.

The planner tries moving the turns closer to each box to shorten detours. It checks each resulting segment against all obstacles. In a narrow room it also tries opposite corners of the cross-section, since a diagonal can give enough separation when neither side alone is wide enough.

### How we check and rank paths

1. **Check the trip.** It must begin at the start, end at the goal and use at most 30 waypoints. Check the space boundaries, altitude and total travel distance.
2. **Check every segment.** Skip boxes whose distance along one axis alone rules out a closer approach. For each remaining box, split the line wherever it crosses a plane through a box face. On each piece, calculate the closest approach to the box, including any minimum between the endpoints. The smallest distance across the whole trip is `min_clearance_m`. Exact contact with the clearance limit is allowed, with a tolerance of 0.000001 m.
3. **Remove near-duplicates.** Reuse earlier comparisons within this request. If a geometric bound proves two paths are too close, skip the detailed comparison. Otherwise, sample each path every 2 cm. Check both directions. Two routes count as different if some sample on one is at least 1.5 m from every sample on the other. Every pair in the selected set must pass.
4. **Rank the routes.** With `shortest`, prefer lower length and break ties with greater clearance. With `clearance`, prefer greater clearance and break ties with lower length. Further ties favour fewer waypoints, then the first smaller coordinate in waypoint order.

Ranking uses the original measurements. Each tie group includes primary values within 0.001 m of the best remaining value. The program rounds the reported metrics to three decimal places.

### What happens when something fails

- **A path fails a check.** The agent rejects it. If it still needs more routes and has attempts left, it gives the model feedback to choose another strategy. Each generator call counts toward a limit of 12 per request, including failed generator calls.
- **A model call fails.** OpenRouter starts each decision with `nvidia/nemotron-3.5-lightning:free`. After a timeout, rate limit, server error or invalid tool response, retries for that decision use `nvidia/nemotron-3.5-super-vl:free`. A failed call gets at most three retries. HTTP 401 and 403 stop immediately. Model retries do not consume route attempts.

The four saved examples used live Nemotron Lightning responses. In the [fallback test log](logs/sample_fallback.jsonl), we simulated a timeout on Lightning. The retry reached Nemotron Super VL through OpenRouter and produced three valid routes. Both models can share the same free usage limits, so switching models may still fail if that limit is reached.

## 5. Change the request and keep the map

A **session** saves the current scene and the most recent attempt history on disk. The next request loads the saved rules and plans again. This lets you change one thing at a time.

| Example follow-up | Effect |
|---|---|
| `An obstacle has appeared from (2,2,2) to (3,3,3). Replan.` | Keep the earlier obstacles and add one box. |
| `Replace all obstacles with a new box from (2,2,2) to (3,3,3).` | Use only the replacement box. |
| `Limit the route to 9 m.` | Apply a 9 m distance cap. If the model omits the change, retry the decision before planning. |
| `Use altitude 4 m and keep the same clearance.` | Change the altitude cap and preserve the clearance and ranking preference. |
| `Go from (1,1,1) to (9,9,9) avoiding the existing obstacles.` | Update both endpoints and keep the map. |

The [follow-up tests](tests/test_followups.py) exercise these instructions with controlled model replies. A failed request leaves the previous session intact.

Run these commands in order after connecting a model. They write to a new folder under `tmp`, keeping the submitted examples in `results` intact.

```powershell
$demo = "tmp/demo-" + [guid]::NewGuid().ToString("N")
python run.py --scene datasets/case_a.json --request "Find three routes and recommend the shortest." --out "$demo/result_A.json" --session "$demo/session.json"
python run.py --scene datasets/case_a.json --request "Use case B obstacles and limit altitude to 4 m." --out "$demo/result_B.json" --session "$demo/session.json"
python run.py --scene datasets/case_a.json --request "Now find the route with the greatest clearance among the feasible routes." --out "$demo/result_B_clearance.json" --session "$demo/session.json"
python run.py --scene datasets/case_c.json --request "Find three routes and recommend the shortest." --out "$demo/result_C.json"
Get-ChildItem $demo
```

The first three commands intentionally use the same scene path and session file. The second imports just the obstacles from `case_b.json` beside the original map and applies the new altitude. The third keeps both obstacles and the 4 m cap. Case C is a separate trip with no session.

### What changed in the recorded runs

| Saved answer | Status | Planning attempts | Rank 1 length | Rank 1 clearance |
|---|---|---:|---:|---:|
| [A · shortest](results/result_A.json) | `ok` | 1 | 9.902 m | 0.500 m |
| [B · new obstacles and altitude](results/result_B.json) | `ok` | 1 | 9.902 m | 0.500 m |
| [B · greatest clearance](results/result_B_clearance.json) | `ok` | 1 | 18.000 m | 3.000 m |
| [C · full wall](results/result_C.json) | `infeasible` | 0 | — | — |

**Why did B get longer?** The short route fits through a 1 m gap with 0.5 m on either side. When the user asks for more clearance, the selected route goes along the outer edge at `y = 10`. It travels about 8.10 m farther and gains 2.5 m of minimum clearance. The start is already 3 m from the first box, so no route can have a greater minimum clearance in this scene.

**Why did C use zero planning attempts?** The start is at `x = 1` and the goal at `x = 9`. Every continuous path must cross `x = 5`. The [wall in case C](datasets/case_c.json) covers every allowed position there. The program proves the trip impossible before calling a route generator.

## 6. Check the work or troubleshoot a run

For an output named `result.json`, open `logs/result.jsonl`. A **JSONL** file holds one event per line. Look for `decision` to see the selected tool, `constraints` to check the active map, `validation` to see why a path failed, and `retry` to see what went wrong. Reusing an output name appends to its log.

| Symptom | What to try |
|---|---|
| Python cannot find `run.py` | Open PowerShell in the extracted folder that contains `run.py`. |
| `ModuleNotFoundError` | Activate the virtual environment and run `python -m pip install -r requirements.txt` again. |
| Missing key or HTTP 401 | Set the key in the same terminal as the run command. Check that it is valid. |
| HTTP 403 or repeated 429 responses | Check model access or rate limits. Wait before trying again, or use another configured provider. |
| A new trip uses old settings | Omit `--session` or choose a fresh session filename. |

The [geometry tests](tests/test_geometry.py) compare the distance calculation with an independent numerical method. The [agent tests](tests/test_agent.py) cover replanning and failures. The [result tests](tests/test_results.py) remeasure saved paths. The [review tests](tests/test_review.py) and [OpenRouter tests](tests/test_openrouter.py) check fixes and fallback behaviour. The [audit tests](tests/test_audit.py) cover six incorrect model replies, 10 m distance limits, narrow rooms and ranking near the separation threshold.

## 7. Where the code lives

To follow a request through the code, start with `execute()` in [run.py](run.py), then open `Agent.plan()` in [navigation/agent.py](navigation/agent.py).

| File or folder | What you’ll find |
|---|---|
| [datasets/](datasets/) | The three input maps |
| [navigation/models.py](navigation/models.py) | The expected types and shapes of map values and proposed changes |
| [navigation/llm.py](navigation/llm.py) | Instructions sent to the model and connections to providers |
| [navigation/constraints.py](navigation/constraints.py) | Checks that protect existing settings during a follow-up |
| [navigation/planner.py](navigation/planner.py) | Four ways to generate possible paths |
| [navigation/geometry.py](navigation/geometry.py) | Distance calculations, path checks and proofs |
| [navigation/ranking.py](navigation/ranking.py) | Route comparison, selection and ordering |
| [schema/result.schema.json](schema/result.schema.json) | A checklist for the shape of an output file, called a JSON schema |
| [results/](results/) and [logs/](logs/) | Saved answers and the events behind them |
| [requirements.txt](requirements.txt) | Packages to install. Pydantic and jsonschema check data, NumPy and SciPy support the calculations, and pytest runs the tests. |

## 8. Switch model providers

Change `LLM_PROVIDER` in PowerShell without editing Python. To return to OpenRouter, set it to `openrouter` and make sure the key is available. The optional variables `OPENROUTER_MODEL` and `OPENROUTER_FALLBACK_MODEL` override the two default model IDs. To use the defaults in a terminal with earlier overrides, run `Remove-Item Env:OPENROUTER_MODEL, Env:OPENROUTER_FALLBACK_MODEL -ErrorAction SilentlyContinue`.

**Local Ollama.** Install and start Ollama first. The example below downloads a model. The default server address is `http://localhost:11434`. Use `OLLAMA_BASE_URL` to change it.

```powershell
$env:LLM_PROVIDER = "ollama"
$env:OLLAMA_MODEL = "qwen2.5:7b"
ollama pull $env:OLLAMA_MODEL
```

**OpenAI-compatible server.** Use the address and model name of your running server. The example assumes a local server on port 8000. The program adds `/chat/completions` to the base URL. Set `OPENAI_API_KEY` in your environment if your server requires authentication.

```powershell
$env:LLM_PROVIDER = "openai"
$env:OPENAI_BASE_URL = "http://localhost:8000/v1"
$env:OPENAI_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
```

## 9. Assumptions and limits

- We reconstructed the three maps from section 9 of the assignment. The official datasets, sample output and schema were absent. The included schema is provisional. We could not verify compatibility with the official evaluator.
- The search has a fixed budget and can miss complicated passages. Rank 1 is the best of the selected routes under the requested preference. A global shortest path is not guaranteed.
- For an empty obstacle list, clearance is `null` because there is no nearest box. Under the assignment’s distance rule, setting clearance to zero permits a path to intersect a box. Use a positive value to require separation.
- The language model can misinterpret ambiguous wording. Use explicit phrases such as `limit altitude to 4 m`, `clearance 0.5 m` and `set goal to (8,9,2)`. The checks cover specific wording and comma-separated triples. Check the active settings in the log.
- OpenRouter was tested live. The Ollama connection was tested with simulated responses. Availability of hosted models can change.
