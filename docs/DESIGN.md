# Design notes

Decisions worth explaining in an interview, and what I'd build next.

## Why text-to-SQL over a pre-aggregated database, not RAG over raw events

Scouting questions are mostly aggregations ("most pressures per 90, min. 270 minutes"). Retrieval over
documents can't sum or rank; SQL can, exactly. Raw StatsBomb events are about 420,000 rows of nested JSON,
so the ETL pre-aggregates them into per-player and per-team match rows. That keeps every query in the
millisecond range and gives the model a small, well-documented schema, which is the biggest single
factor in text-to-SQL accuracy.

## Why a hand-written agent loop

The SDK's tool runner would save about 40 lines, but the eval and the demo need a full trace of every
step (reasoning summary, SQL, rows returned, timing, token usage). Owning the loop also makes the
failure modes explicit: refusals, `max_tokens`, `pause_turn`, a step limit, and one nudge if the model
answers in prose instead of calling `submit_answer`.

## Why a structured final answer

`submit_answer` returns `entities`, `value` and `answerable` alongside the prose answer. That turns
grading into code instead of an LLM judge, so eval results are deterministic, free and reproducible.
The prose `answer` is still what a user sees.

## Why gold SQL instead of hard-coded answers

If the ETL changes (say, a new definition of progressive passes), hard-coded answers silently go stale.
Gold queries are re-run against the same database the agent sees, and CI checks that every one still
returns a result.

## Safety model

Treat model-written SQL like user input: read-only file, `PRAGMA query_only`, single statement,
an SQLite authorizer that allows only reads, a 5-second timeout and a 50-row cap. The authorizer is the
layer that actually enforces the rule; the string checks give the model clearer error messages.

## Unanswerable questions

Four eval questions can't be answered from the data (another tournament, market value, a player whose
team didn't qualify, distance covered). An agent that invents plausible numbers is worse than one that
says "not in the data", so those questions test for that behaviour directly.

## Known limitations

- Two international tournaments only; small samples, so per-90 rankings need a minutes filter.
- Possession share is approximated from event durations.
- Position groups come from StatsBomb's positions, so a winger listed as "Right Midfield" counts as MID.
- The eval set is 33 questions written by one person; it measures this agent on this data, not
  text-to-SQL in general.

## Next steps

The first local eval and an error analysis are in the README (qwen3:8b went from 23/33 to 27/33 after prompt fixes). Not built yet:

1. Run the eval across more models and effort levels and chart accuracy against cost and latency.
2. Add club data (StatsBomb has several open league seasons) and a "find similar players" tool using
   cosine similarity over per-90 profiles.
3. Multi-turn chat with follow-ups ("now only defenders").
4. Deploy the demo (Streamlit Community Cloud) with a replay mode that shows saved runs, so it needs no
   model or API key.
