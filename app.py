from __future__ import annotations

import os
import streamlit as st
from cricket_prediction import (
    CricketMatchupAgent,
    MatchupAnalyzer,
    build_sample_dataset,
    load_csv_dataset,
)

st.set_page_config(page_title="Cricket Matchup AI Agent", page_icon="🏏")
st.title("🏏 Cricket Matchup Prediction Agent")

# Load GEMINI_API_KEY from Streamlit Secrets (when deployed on Streamlit Cloud)
if not os.getenv("GEMINI_API_KEY"):
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY")
        if secret_key:
            os.environ["GEMINI_API_KEY"] = str(secret_key)
    except Exception:
        pass


@st.cache_resource
def load_agent(csv_path: str | None = None, has_api_key: bool = False):
    events = load_csv_dataset(csv_path) if csv_path else build_sample_dataset()
    analyzer = MatchupAnalyzer(events)
    return CricketMatchupAgent(analyzer), analyzer


has_key = bool(os.getenv("GEMINI_API_KEY"))
agent, analyzer = load_agent(has_api_key=has_key)

with st.sidebar:
    st.subheader("Status")
    st.write(f"Loaded players: **{len(analyzer.batters)}** batters, **{len(analyzer.bowlers)}** bowlers")
    if has_key:
        st.success("Gemini AI mode: ON (worldwide fallback enabled)")
    else:
        st.info("Gemini AI mode: OFF (using local dataset stats)")
        st.caption("Add `GEMINI_API_KEY` in Streamlit Cloud → Settings → Secrets for worldwide player analysis.")

query = st.text_input(
    "Ask about any batter vs bowler matchup:",
    placeholder="e.g. Virat Kohli vs Jasprit Bumrah in T20",
)

if st.button("Analyze Matchup") and query.strip():
    with st.spinner("Analyzing..."):
        result = agent.answer(query.strip())
    st.code(result, language="text")
