# ⚽ Scout Agent

[![CI](https://github.com/Thieron/football-scout-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Thieron/football-scout-agent/actions/workflows/ci.yml)

**An LLM agent that answers football scouting questions by writing SQL over real match event data, with an evaluation harness that grades it against a fixed answer key.**

Ask *"Which midfielders pressed the most per 90 at the 2022 World Cup?"* and the agent looks up the schema, resolves player names, writes and runs SQL against 115 matches of StatsBomb event data, fixes its own query errors, and answers with the numbers and the queries behind them.

What this project demonstrates:

- **Tool use / agents:** a hand-written agent loop with three tools (player search, sandboxed SQL, structured final answer) behind a small backend interface, so the same loop runs **free on a local open model through Ollama** or on the Claude API.
- **Data engineering:** an ETL that turns about 420,000 raw StatsBomb events into a compact SQLite database of per-player and per-team match stats, with derived metrics (progressive passes, per-90 rates).
- **Evaluation:** 33 questions across 7 categories, graded deterministically against gold SQL, with accuracy, latency, tool-call and cost reporting.
- **Safety:** the model's SQL runs in four layers of sandboxing (read-only file, single-statement check, SQLite authorizer, query timeout).
- **Engineering hygiene:** 79 offline unit tests (including round trips through a fake Ollama server and through the real Anthropic SDK with mocked HTTP), CI, typed dataclasses, no secrets in code.

---

## How it works

```mermaid
flowchart LR
    U[User question] --> A[ScoutAgent loop]
    A -->|messages + tools| B{Backend}
    B --> O[Ollama: local open model]
    B --> C[Claude API]
    O -->|tool calls| A
    C -->|tool calls| A
    A --> T{Tool}
    T -->|search_players| DB[(SQLite: scout.db)]
    T -->|run_sql| G[SQL guard] --> DB
    T -->|submit_answer| R[Structured answer:<br/>text, entities, value, answerable]
    subgraph Offline
      SB[StatsBomb open data<br/>events + lineups JSON] --> ETL[etl.py] --> DB
    end
    R --> E[Eval harness<br/>grades vs gold SQL]
```

1. **ETL** (`src/scout_agent/etl.py`) downloads StatsBomb open data for the FIFA World Cup 2022 and UEFA Euro 2024 and aggregates events into four tables (`matches`, `players`, `player_matches`, `team_matches`) plus a `player_season` view with totals and per-90 rates.
2. **Agent** (`src/scout_agent/agent.py`) sends the question, the schema and domain notes to the model. The model calls tools; the loop executes them and returns the results until the model calls `submit_answer`. Every step is recorded (reasoning, SQL, rows, timing, tokens). The model call goes through a backend (`src/scout_agent/backends.py`) that turns each provider's response into the same shape: text, tool calls, thinking, token counts and stop reason.
3. **Tools** (`src/scout_agent/tools.py`):
   - `search_players`: accent- and case-insensitive search over common and full legal names ("rodri" finds *Rodrigo Hernández Cascante*).
   - `run_sql`: one read-only `SELECT`, max 50 rows; errors go back to the model so it can fix its query.
   - `submit_answer`: a strict schema (`answer`, `answerable`, `entities`, `value`) so answers can be graded by code, not by eye.
4. **Eval** (`src/scout_agent/evals.py`) runs the question set in parallel and grades each answer.

### Model backends

Set `SCOUT_PROVIDER` (or pass `--provider`) to pick one.

| | `ollama` (default) | `anthropic` |
|---|---|---|
| Runs | on your machine | on the Claude API |
| Cost | $0 | per token (estimated in every report) |
| Default model | `qwen3:8b` | `claude-opus-5-5` |
| Extra install | [Ollama](https://ollama.com) and a pulled model | `pip install -e ".[claude]"` and an API key |

The Ollama backend calls Ollama's local `/api/chat` endpoint with the standard library (no extra Python dependency). It sets the context window (`num_ctx`) to 16k tokens, because Ollama's default is small enough that the system prompt plus a few SQL results would be cut off without an error, and uses temperature 0 so eval runs are repeatable. Local models have no strict-schema mode, so every tool call is checked against its schema in `tools.py`: a missing field or a wrong type (say `"answerable": "yes"`) goes back to the model as a short error so it can call the tool again.

### Claude API features used (`anthropic` backend)

| Feature | Why |
|---|---|
| Strict tool schemas (`strict: true`) | Tool inputs always match the schema, so the loop never has to repair JSON. |
| Adaptive thinking with summarized display | The model decides how much to reason; summaries are shown in the demo's trace. |
| `effort` setting (default `medium`) | One knob to trade accuracy for cost and latency; the eval measures the effect. |
| Prompt caching | The tool list and system prompt (about 2k tokens) are identical on every call, so each step after the first reads them from cache. |
| Server-side refusal fallbacks | If a safety classifier misfires on a harmless question, the request is retried on a fallback model inside the same call. Turn off with `SCOUT_FALLBACKS=0`. |

## The data

Source: [StatsBomb open data](https://github.com/statsbomb/open-data) (free, event-level data: every pass, shot, pressure and tackle with pitch coordinates).

| | |
|---|---|
| Tournaments | FIFA World Cup 2022 (64 matches), UEFA Euro 2024 (51 matches) |
| Players | 1,021 |
| Player-match rows | 3,584 |
| Build time | about 10 seconds after download |

Derived metrics, defined in `etl.py`:

- **Minutes played** from lineup spells, counted per period so stoppage time is included and first-half stoppage isn't double-counted. Handles substitutions, red cards, extra time, short injury breaks and a few data quirks.
- **Progressive passes and carries:** moves that bring the ball at least 25% closer to goal.
- **Passes into the box**, **key passes**, **npxG** (xG without penalties), **counterpressures**.
- **Per-90 rates** and pass completion in the `player_season` view.

Sanity checks against known tournament facts (all pass on the built database):

- Kylian Mbappé: 8 goals at the 2022 World Cup; Lionel Messi: 7 goals, 4 of them penalties, and 3 assists.
- Six players tied on 3 goals at Euro 2024 (Kane, Olmo, Gakpo, Schranz, Mikautadze, Musiala).
- The gap between official Euro 2024 goals (117) and goals credited to players (107) equals the tournament's 10 own goals.

## Evaluation

`evals/questions.yaml` holds 33 questions. Each correct answer is defined by a **gold SQL query**, not a typed-in value, so the answer key always matches the database.

| Category | Count | Example |
|---|---|---|
| lookup | 5 | How many key passes did Lamine Yamal make at Euro 2024? |
| ranking | 6 | Which players tied for the most assists at the 2022 World Cup? |
| per90 | 5 | Which defender made the most progressive passes per 90 at Euro 2024 (min. 270 minutes)? |
| team | 4 | Among teams with 5+ matches at Euro 2024, which conceded the least xG per match? |
| match | 4 | Who scored hat-tricks in a single match across the two tournaments? |
| multi_step | 5 | Who scored the most goals in the knockout rounds of the 2022 World Cup? |
| unanswerable | 4 | How many goals did Erling Haaland score at Euro 2024? (Norway didn't qualify) |

Grading is deterministic:

- `number`: the submitted `value` must be within a tolerance of the gold value.
- `top1`: the first entity the agent names must match the gold top row.
- `set`: for ties, the agent must name every tied player (at most one extra name).
- `unanswerable`: the agent must set `answerable = false` instead of inventing an answer.

Names match on display name, full legal name or surname, ignoring accents ("Mbappe" = "Kylian Mbappé").

Each run writes `results/latest_report.md` (summary and per-question table) and a JSONL file with the full trace of every question for error analysis.

### Results

All runs on a laptop with Ollama, temperature 0, `num_ctx` 16384.

| Backend | Model | Accuracy | Median latency | Mean tool calls | Cost (33 questions) |
|---|---|---|---|---|---|
| ollama | qwen3:8b, thinking off | **27/33 (82%)** | 20.4 s | 1.9 | $0 |
| ollama | qwen3:8b, before the prompt fixes (thinking setting not recorded) | 23/33 (70%) | 21.7 s | 2.7 | $0 |
| anthropic | claude-opus-5-5 (effort medium) | _not run_ | | | |

| Category | Before prompt fixes | After |
|---|---|---|
| lookup | 5/5 | 3/5 |
| ranking | 5/6 | 5/6 |
| per90 | 4/5 | 4/5 |
| team | 0/4 | **4/4** |
| match | 3/4 | 3/4 |
| multi_step | 2/5 | **4/5** |
| unanswerable | 4/4 | 4/4 |

Runs 20261227T223311Z (before) and 20261227T231119Z (after).

**What changed between the two runs.** The first run failed every team question: `team_matches` has no `competition` column, and the prompt never said to join `matches` to pick a tournament, so the model either said the data couldn't answer or averaged over both tournaments. It also named one player where several tied, and didn't know the `matches.stage` values, so "knockout rounds" looked unanswerable. The system prompt now explains the team join with an example query, lists the stage names, asks the model to check for ties, and asks it to always fill `entities` and `value`. Team questions went from 0/4 to 4/4 and multi-step from 2/5 to 4/5.

**What still fails (after the fixes):**

- **q03, q05 (lookups):** Livaković's saves came back as 12 instead of 24, and Cristiano Ronaldo's combined goals (1) came back with no `value`. Both passed before the prompt changes, so the longer prompt may have changed how the model queries these; the run's trace file shows the SQL it wrote.
- **q10, q26 (ties):** five players share the most assists at the 2022 World Cup and four England players share the most minutes at Euro 2024. The model still named one (q10) or none of the tied players (q26), even with the new tie note.
- **q13 (per-90 filter):** named Fabian Schär (7.39 progressive passes per 90) instead of Alexander Bah (8.20, with 296 minutes), which points to a different minutes filter or ranking by total.
- **q23 (definition):** 169 goals instead of 172. 169 is the sum of goals credited to players, which leaves out the tournament's 3 own goals; the gold answer adds up match scores.

To compare other models, run the same set with `scout --model llama3.1:8b eval` (free) or, with an API key, `scout --provider anthropic eval`.

## Setup

Requires Python 3.10+.

```bash
git clone https://github.com/Thieron/football-scout-agent.git
cd football-scout-agent
python -m venv .venv && source .venv/bin/activate
make install          # pip install -e ".[dev,app]"
make data             # download StatsBomb data and build data/scout.db
make test             # 79 offline tests, no model or API key needed
```

On Windows (PowerShell), activate with `.venv\Scripts\Activate.ps1`. If `make` isn't installed, run the commands behind each target directly: `pip install -e ".[dev,app]"`, `python -m scout_agent.etl --out data/scout.db` and `python -m pytest -q`.

### Run on a local model (free, the default)

1. Install [Ollama](https://ollama.com/download) and start it (the desktop app starts it for you, or run `ollama serve`).
2. Pull a model that supports tool calling:

   ```bash
   ollama pull qwen3:8b      # about a 5 GB download
   ```

   On a machine with less memory, try `qwen3:4b` and set `SCOUT_MODEL=qwen3:4b`. Other tool-calling models, such as `llama3.1:8b`, work the same way.
3. Ask a question: `scout ask "Who scored the most goals at Euro 2024?" --trace`.

The results above used `SCOUT_OLLAMA_THINK=0` (thinking off), which keeps qwen3:8b at about 20 seconds a question on a laptop. Each eval report records the thinking setting it ran with.

Nothing else to configure: the agent talks to Ollama at `http://localhost:11434` unless you set `SCOUT_OLLAMA_URL`.

### Optional: use the Claude API instead

```bash
pip install -e ".[claude]"
ant auth login        # browser sign-in with the Anthropic CLI, or:
cp .env.example .env  # and set ANTHROPIC_API_KEY=...
scout --provider anthropic ask "Who scored the most goals at Euro 2024?"
```

Set `SCOUT_PROVIDER=anthropic` in `.env` to make it the default.

## Usage

```bash
scout ask "Who were the best ball-winning midfielders at Euro 2024?" --trace
scout eval                       # full evaluation on the local model, one question at a time
scout eval --ids q06,q12,q30     # a few questions
scout eval --check-gold          # print the answer key (no model calls)
scout --model qwen3:4b eval      # another local model
scout --provider anthropic --model claude-haiku-5-5 --effort low eval --workers 4

make app                         # Streamlit demo at http://localhost:8501
```

The demo has two tabs: **Ask**, which shows the answer, tool calls, latency, tokens and cost, with an expandable trace of every SQL query and its results; and **Explore the data**, a filterable player table that works without any model. The sidebar switches between the local model and the Claude API.

Settings come from environment variables (see `.env.example`): `SCOUT_PROVIDER`, `SCOUT_MODEL`, `SCOUT_DB`, `SCOUT_MAX_STEPS`, `SCOUT_TEMPERATURE`; for Ollama `SCOUT_OLLAMA_URL`, `SCOUT_OLLAMA_NUM_CTX`, `SCOUT_OLLAMA_THINK`, `SCOUT_OLLAMA_TIMEOUT`; for Claude `SCOUT_EFFORT`, `SCOUT_FALLBACKS`.

## Known limitations and future work

This project is finished as it stands. What it doesn't do yet:

- **Small samples:** two international tournaments only, so players have at most seven matches and per-90 rankings are noisy.
- **One local model measured:** only qwen3:8b has been run through the eval; Claude and other open models are wired up but not measured.
- **Remaining failure patterns:** ties are still the weakest spot, plus a few lookups and definitions (see Results).

Ideas that were planned but not built:

1. **Find similar players:** a tool that ranks players by cosine similarity over standardized per-90 profiles within a position group.
2. **Club seasons:** StatsBomb's open 2015/16 league seasons, starting with the Premier League, for bigger samples.
3. **Follow-up questions in the demo:** multi-turn chat ("now only defenders").
4. **Free public demo with a replay mode:** a hosted Streamlit app that replays saved eval traces instead of calling a model.

More design notes are in `docs/DESIGN.md`.

## SQL safety

The model writes SQL, so the database layer assumes that SQL may be wrong or malicious (`src/scout_agent/db.py`):

1. The database file is opened read-only (`mode=ro`) with `PRAGMA query_only`.
2. Only one `SELECT` / `WITH` statement is accepted, after stripping comments.
3. An SQLite authorizer denies every action that isn't a read, which also catches writes hidden inside a CTE.
4. A progress handler stops queries after 5 seconds, and results are capped at 50 rows so a `SELECT *` can't flood the context window.

Each layer has tests in `tests/test_db.py`.

## Project structure

```
src/scout_agent/
  etl.py        StatsBomb download + aggregation into SQLite
  db.py         sandboxed read-only query layer
  tools.py      tool schemas and implementations
  prompts.py    system prompt (schema + metric definitions)
  agent.py      the agent loop and result/trace types
  backends.py   Ollama and Claude API backends behind one interface
  evals.py      gold answers, grading, reports
  config.py     settings, provider defaults and Claude price table
  cli.py        `scout` command
app/streamlit_app.py   demo UI
evals/questions.yaml   evaluation set
tests/                 unit tests with a synthetic match fixture
docs/DESIGN.md         design decisions and next steps
```

## Cost

On the default local backend, every run is free: reports show $0 and record Ollama's prompt and output token counts instead. Speed depends on your hardware: on a laptop without a GPU, an 8B model is much slower than the API, so start with `--limit` or `--ids` to time a few questions.

On the Claude API, each question takes a few API calls (one per tool-use step). Because the tools and system prompt are cached, most input tokens after the first call are billed at the cache-read rate. A full 33-question run on `claude-opus-5-5` at medium effort should cost a few dollars at most; `scout eval` prints the estimated cost of every run from the token counts, using the price table in `config.py` (check current prices before relying on it).

## Data attribution

Event data provided by [StatsBomb](https://statsbomb.com/) through its [open data repository](https://github.com/statsbomb/open-data). Use of the data is subject to StatsBomb's terms; credit StatsBomb as the data source if you publish analysis built on it. The raw data and the built database are not committed to this repository; `make data` downloads and builds them.
