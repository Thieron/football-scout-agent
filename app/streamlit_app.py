"""Streamlit demo: ask the scouting agent a question and see how it got the answer.

Run with:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import os
import sqlite3
from dataclasses import replace

import pandas as pd
import streamlit as st

from scout_agent.agent import ScoutAgent
from scout_agent.config import DEFAULT_MODELS, PROVIDERS, Settings
from scout_agent.db import ScoutDB

EXAMPLES = [
    "Which midfielders pressed the most per 90 at the 2022 World Cup?",
    "Compare Lamine Yamal and Jamal Musiala at Euro 2024 as chance creators.",
    "Which centre-backs were best at progressing the ball at Euro 2024?",
    "Who outperformed their xG the most at the 2022 World Cup?",
    "Which team pressed the most per match at the 2022 World Cup, and did it win more often?",
]

st.set_page_config(page_title="Scout Agent", page_icon="⚽", layout="wide")


@st.cache_resource
def get_db(path: str) -> ScoutDB:
    return ScoutDB(path)


def parse_table(text: str) -> pd.DataFrame | None:
    """Turn the agent's pipe-table tool output back into a DataFrame for display."""
    lines = [ln for ln in text.splitlines() if ln and not ln.startswith("(")]
    if len(lines) < 2:
        return None
    header = [h.strip() for h in lines[0].split(" | ")]
    rows = [[c.strip() for c in ln.split(" | ")] for ln in lines[1:]]
    if any(len(r) != len(header) for r in rows):
        return None
    return pd.DataFrame(rows, columns=header)


settings = Settings.from_env()

with st.sidebar:
    st.header("Settings")
    provider = st.radio(
        "Model backend",
        list(PROVIDERS),
        index=list(PROVIDERS).index(settings.provider) if settings.provider in PROVIDERS else 0,
        format_func={"ollama": "Local model (Ollama, free)", "anthropic": "Claude API"}.get,
    )
    if provider == "ollama":
        model = st.text_input(
            "Ollama model",
            value=settings.model if settings.provider == "ollama" else DEFAULT_MODELS["ollama"],
            help="Any model you have pulled with `ollama pull` that supports tool calling.",
        )
        effort = settings.effort
    else:
        model = st.selectbox(
            "Model",
            ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"],
            index=0,
            help="Opus is the most accurate; Sonnet and Haiku are cheaper and faster.",
        )
        effort = st.select_slider("Effort", ["low", "medium", "high"], value=settings.effort)
    st.divider()
    st.caption(
        "Data: StatsBomb open data for the FIFA World Cup 2022 (64 matches) and UEFA Euro 2024 "
        "(51 matches), aggregated into per-player and per-team match stats."
    )
    if provider == "ollama":
        st.info(f"Runs on your machine through Ollama at {settings.ollama_url}. Start it with "
                "`ollama serve` and pull the model first. The Explore tab works without a model.")
    elif not os.environ.get("ANTHROPIC_API_KEY") and not os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        st.info("No ANTHROPIC_API_KEY found. If you used `ant auth login`, you're set; otherwise "
                "the Ask tab needs a key. The Explore tab works without one.")

try:
    db = get_db(str(settings.db_path))
except FileNotFoundError as err:
    st.error(str(err))
    st.stop()

st.title("⚽ Scout Agent")
st.write(
    "Ask a scouting question in plain English. An AI agent writes SQL against two tournaments of "
    "match event data, checks the results and answers with the numbers behind it."
)

ask_tab, explore_tab = st.tabs(["Ask", "Explore the data"])

with ask_tab:
    cols = st.columns(len(EXAMPLES))
    for col, example in zip(cols, EXAMPLES, strict=True):
        if col.button(example, width="stretch"):
            st.session_state["question"] = example

    question = st.text_input("Your question", key="question", placeholder=EXAMPLES[0])
    if st.button("Ask", type="primary", disabled=not question):
        agent = ScoutAgent(db, settings=replace(settings, provider=provider, model=model, effort=effort))
        with st.spinner("Querying the data..."):
            result = agent.run(question)

        if result.error:
            st.error(result.error)
        else:
            st.subheader("Answer")
            if not result.answerable:
                st.warning("The data can't fully answer this question.")
            st.markdown(result.answer)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Tool calls", result.tool_calls)
        m2.metric("Latency", f"{result.latency_s:.1f}s")
        m3.metric("Tokens", f"{sum(result.usage.values()):,}")
        m4.metric("Est. cost", f"${result.cost_usd:.3f}" if result.cost_usd is not None else "n/a",
                  help="Local models cost nothing per token." if result.provider == "ollama" else None)

        with st.expander("How the agent got there", expanded=False):
            for step in result.steps:
                if step.kind == "thinking":
                    st.markdown(f"**Reasoning summary**\n\n> {step.output.strip()}")
                elif step.kind == "tool_call" and step.name == "run_sql":
                    st.markdown(f"**SQL** · {step.input.get('purpose', '')} · {step.elapsed_ms:.0f} ms")
                    st.code(step.input.get("query", ""), language="sql")
                    table = None if step.is_error else parse_table(step.output or "")
                    if table is not None:
                        st.dataframe(table, width="stretch", hide_index=True)
                    else:
                        st.text(step.output)
                elif step.kind == "tool_call":
                    st.markdown(f"**{step.name}** `{step.input}`")
                    st.text((step.output or "")[:2000])
                elif step.kind == "error":
                    st.error(step.output)

with explore_tab:
    st.write("Browse the per-tournament player table the agent queries (no API key needed).")
    c1, c2, c3 = st.columns(3)
    competition = c1.selectbox("Tournament", ["FIFA World Cup", "UEFA Euro"])
    group = c2.selectbox("Position", ["All", "GK", "DEF", "MID", "FWD"])
    min_minutes = c3.slider("Minimum minutes", 0, 700, 270, step=30)
    sql = (
        "SELECT display_name AS player, team, position_group AS pos, matches, minutes, goals, assists, xg, "
        "npxg_p90, key_passes_p90, progressive_passes_p90, pressures_p90, tackles_interceptions_p90, "
        "pass_completion_pct FROM player_season WHERE competition = ? AND minutes >= ?"
    )
    params: list = [competition, min_minutes]
    if group != "All":
        sql += " AND position_group = ?"
        params.append(group)
    with sqlite3.connect(f"file:{settings.db_path.resolve()}?mode=ro", uri=True) as conn:
        df = pd.read_sql_query(sql + " ORDER BY minutes DESC", conn, params=params)
    st.dataframe(df, width="stretch", hide_index=True)
