from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
from cricket_prediction import (
    CRICSHEET_URLS,
    CricketMatchupAgent,
    MatchupAnalyzer,
    build_sample_dataset,
    download_cricsheet_dataset,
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


@st.cache_resource(show_spinner="Loading cricket ball-by-ball dataset...")
def load_analyzer(dataset_path: str | None = None) -> MatchupAnalyzer:
    events = load_csv_dataset(dataset_path) if dataset_path else build_sample_dataset()
    return MatchupAnalyzer(events)


def _find_local_datasets() -> dict[str, str]:
    found: dict[str, str] = {}
    data_dir = Path("data")
    if data_dir.exists():
        for key, url in CRICSHEET_URLS.items():
            candidate = data_dir / url.rsplit("/", 1)[-1]
            if candidate.exists():
                found[f"Worldwide {key.upper()} (Cricsheet)"] = str(candidate)
    return found


with st.sidebar:
    st.subheader("Worldwide Data Source")
    dataset_options = _find_local_datasets()
    dataset_options["Built-in sample (demo only)"] = ""

    selected_label = st.selectbox(
        "Active dataset",
        options=list(dataset_options.keys()),
        index=0,
    )
    selected_path = dataset_options[selected_label] or None

    with st.expander("Download Worldwide Cricsheet Data"):
        dl_choice = st.selectbox(
            "Select archive",
            options=sorted(CRICSHEET_URLS.keys()),
            index=sorted(CRICSHEET_URLS.keys()).index("t20s"),
            format_func=lambda k: k.upper(),
        )
        if st.button("Download Now"):
            with st.spinner(f"Downloading {dl_choice.upper()} ball-by-ball archive..."):
                try:
                    out_file = download_cricsheet_dataset(dl_choice)
                    st.success(f"Downloaded {out_file}! Select it above.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Download failed: {exc}")

    st.divider()
    st.subheader("Gemini AI (Any Player Worldwide)")
    user_api_key = st.text_input(
        "Gemini API Key (optional)",
        type="password",
        placeholder="Paste key to analyze ANY player pair",
        help="Enables AI-powered analysis for players not in the local CSV (including retired legends).",
    )
    if user_api_key.strip():
        os.environ["GEMINI_API_KEY"] = user_api_key.strip()

    has_key = bool(os.getenv("GEMINI_API_KEY"))

analyzer = load_analyzer(selected_path)
agent = CricketMatchupAgent(analyzer, use_llm=has_key)

with st.sidebar:
    st.divider()
    st.subheader("Status")
    st.write(f"Loaded: **{len(analyzer.batters):,}** batters, **{len(analyzer.bowlers):,}** bowlers")
    if has_key:
        st.success("Gemini AI mode: ON (any player worldwide)")
    else:
        st.info("Gemini AI mode: OFF")
        st.caption("Download Cricsheet data above OR enter a Gemini API key to analyze any player worldwide.")

st.caption(
    "Enter any batter vs bowler matchup (e.g. `Virat Kohli vs Jasprit Bumrah in T20`, "
    "`Babar Azam vs Mitchell Starc in ODI`, or `Gautam Gambhir vs Shane Warne`)."
)

query = st.text_input(
    "Ask about any batter vs bowler matchup:",
    placeholder="e.g. Virat Kohli vs Jasprit Bumrah in T20",
)

if st.button("Analyze Matchup") and query.strip():
    with st.spinner("Analyzing..."):
        result = agent.answer(query.strip())
    st.code(result, language="text")
