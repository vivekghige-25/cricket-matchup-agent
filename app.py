from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
from cricket_prediction import (
    CRICSHEET_URLS,
    CricketMatchupAgent,
    MatchupAnalyzer,
    MatchupStats,
    build_sample_dataset,
    download_cricsheet_dataset,
    load_csv_dataset,
)

st.set_page_config(
    page_title="Cricket Matchup AI Agent",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom Styling
# ---------------------------------------------------------------------------

st.markdown(
    """
    <style>
    .hero-card {
        background: linear-gradient(135deg, #0b3d2e 0%, #145a32 55%, #1e8449 100%);
        border: 1px solid rgba(255, 255, 255, 0.14);
        border-radius: 16px;
        padding: 1.6rem 2rem;
        margin-bottom: 1.2rem;
        color: #ffffff;
        box-shadow: 0 8px 24px rgba(11, 61, 46, 0.22);
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        font-size: 1rem;
        opacity: 0.9;
        margin: 0 0 0.9rem 0;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .badge {
        display: inline-block;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        background: rgba(255, 255, 255, 0.16);
        color: #ffffff;
        border: 1px solid rgba(255, 255, 255, 0.22);
    }
    .badge-ai-on {
        background: rgba(241, 196, 15, 0.25);
        border-color: rgba(241, 196, 15, 0.65);
        color: #fef9e7;
    }
    .vs-banner {
        background: linear-gradient(90deg, #111827 0%, #1f2937 50%, #111827 100%);
        border-radius: 14px;
        padding: 1.15rem 1.5rem;
        color: #ffffff;
        text-align: center;
        margin: 0.75rem 0 1.1rem 0;
        border: 1px solid rgba(255, 255, 255, 0.08);
    }
    .vs-players {
        font-size: 1.5rem;
        font-weight: 800;
        margin-bottom: 0.35rem;
    }
    .vs-accent {
        color: #f4d03f;
        margin: 0 0.6rem;
        font-size: 1.1rem;
    }
    .vs-meta {
        font-size: 0.9rem;
        opacity: 0.88;
    }
    .edge-wrap {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin: 0.6rem 0 1rem 0;
    }
    .edge-labels {
        display: flex;
        justify-content: space-between;
        font-size: 0.88rem;
        font-weight: 700;
        color: #1e293b;
        margin-bottom: 0.45rem;
    }
    .edge-track {
        width: 100%;
        height: 16px;
        border-radius: 999px;
        background: linear-gradient(90deg, #dc2626 0%, #f59e0b 50%, #16a34a 100%);
        position: relative;
        overflow: visible;
    }
    .edge-marker {
        position: absolute;
        top: -4px;
        width: 6px;
        height: 24px;
        background: #0f172a;
        border: 2px solid #ffffff;
        border-radius: 4px;
        transform: translateX(-50%);
    }
    .edge-caption {
        text-align: center;
        font-size: 0.86rem;
        color: #334155;
        margin-top: 0.55rem;
        font-weight: 600;
    }
    .insight-box {
        background: #ecfdf5;
        border-left: 5px solid #10b981;
        border-radius: 8px;
        padding: 0.9rem 1.1rem;
        color: #064e3b;
        margin-top: 0.7rem;
        font-size: 0.95rem;
    }
    .ai-box {
        background: #fffbeb;
        border-left: 5px solid #f59e0b;
        border-radius: 8px;
        padding: 0.9rem 1.1rem;
        color: #78350f;
        margin-top: 0.7rem;
        font-size: 0.95rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Secrets, Data & Agent Caching
# ---------------------------------------------------------------------------

if not os.getenv("GEMINI_API_KEY"):
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY")
        if secret_key:
            os.environ["GEMINI_API_KEY"] = str(secret_key)
    except Exception:
        pass


@st.cache_resource(show_spinner="Loading cricket ball-by-ball dataset...")
def load_analyzer(dataset_paths: tuple[str, ...]) -> MatchupAnalyzer:
    if not dataset_paths:
        return MatchupAnalyzer(build_sample_dataset())
    all_events = []
    for p in dataset_paths:
        all_events.extend(load_csv_dataset(p))
    return MatchupAnalyzer(all_events)


def _find_local_datasets() -> dict[str, tuple[str, ...]]:
    found: dict[str, tuple[str, ...]] = {}
    all_paths: list[str] = []
    data_dir = Path("data")
    if data_dir.exists():
        for key, url in CRICSHEET_URLS.items():
            candidate = data_dir / url.rsplit("/", 1)[-1]
            if candidate.exists():
                found[f"Worldwide {key.upper()} (Cricsheet)"] = (str(candidate),)
                all_paths.append(str(candidate))
    if len(all_paths) > 1:
        found = {"🌍 All Downloaded Formats (Combined)": tuple(all_paths), **found}
    return found


def render_edge_gauge(stats: MatchupStats) -> None:
    pos = max(2.0, min(98.0, stats.batter_edge_score))
    st.markdown(
        f"""
        <div class="edge-wrap">
            <div class="edge-labels">
                <span>🎯 {stats.bowler} (Bowler Edge)</span>
                <span>⚖️ Even (50)</span>
                <span>🏏 {stats.batter} (Batter Edge)</span>
            </div>
            <div class="edge-track">
                <div class="edge-marker" style="left: {pos}%;"></div>
            </div>
            <div class="edge-caption">
                Edge Score: {stats.batter_edge_score}/100 &nbsp;•&nbsp;
                Outlook: {stats.predicted_winner} &nbsp;•&nbsp;
                Confidence: {stats.confidence}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_matchup_visuals(
    stats: MatchupStats,
    phase_splits: dict[str, MatchupStats],
    format_splits: dict[str, MatchupStats],
    agent: CricketMatchupAgent,
) -> None:
    scope_parts = [p for p in [stats.match_format, stats.phase] if p]
    scope = " • ".join(scope_parts) if scope_parts else "All Formats & Phases"
    dismissal_str = (
        ", ".join(f"{k}: {v}" for k, v in stats.dismissal_types.items())
        if stats.dismissal_types
        else "None"
    )
    avg_str = f"{stats.average:.1f}" if stats.average is not None else "Not Out"

    st.markdown(
        f"""
        <div class="vs-banner">
            <div class="vs-players">
                {stats.batter}<span class="vs-accent">VS</span>{stats.bowler}
            </div>
            <div class="vs-meta">{scope} &nbsp;|&nbsp; Dismissals: {dismissal_str}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Runs Scored", f"{stats.runs}", f"4s: {stats.fours}  |  6s: {stats.sixes}")
    c2.metric("Balls Faced", f"{stats.balls}", f"Dots: {stats.dot_pct:.1f}%")
    c3.metric("Strike Rate", f"{stats.strike_rate:.1f}", f"Boundary: {stats.boundary_pct:.1f}%")
    c4.metric("Dismissals", f"{stats.dismissals}", f"Avg: {avg_str}")

    render_edge_gauge(stats)

    p1, p2 = st.columns(2)
    p1.metric("Projected Runs (Next 12 Balls)", f"~{stats.projected_runs_per_12_balls}")
    p2.metric("Wicket Risk (Next 12 Balls)", f"{stats.dismissal_prob_per_12_balls}%")

    # Visual breakdowns
    chart_cols = st.columns(2)
    if len(phase_splits) > 1:
        with chart_cols[0]:
            st.markdown("#### Phase-wise Strike Rate")
            phase_sr = {p: ps.strike_rate for p, ps in phase_splits.items()}
            st.bar_chart(phase_sr, color="#1e8449")
            with st.expander("View Phase Stats Table"):
                st.dataframe(
                    [
                        {
                            "Phase": p,
                            "Runs": ps.runs,
                            "Balls": ps.balls,
                            "Wickets": ps.dismissals,
                            "SR": ps.strike_rate,
                            "Dot %": ps.dot_pct,
                            "Edge": ps.batter_edge_score,
                        }
                        for p, ps in phase_splits.items()
                    ],
                    use_container_width=True,
                    hide_index=True,
                )

    if len(format_splits) > 1:
        target_col = chart_cols[1] if len(phase_splits) > 1 else chart_cols[0]
        with target_col:
            st.markdown("#### Format-wise Strike Rate")
            fmt_sr = {f: fs.strike_rate for f, fs in format_splits.items()}
            st.bar_chart(fmt_sr, color="#2563eb")
            with st.expander("View Format Stats Table"):
                st.dataframe(
                    [
                        {
                            "Format": f,
                            "Runs": fs.runs,
                            "Balls": fs.balls,
                            "Wickets": fs.dismissals,
                            "SR": fs.strike_rate,
                            "Dot %": fs.dot_pct,
                            "Edge": fs.batter_edge_score,
                        }
                        for f, fs in format_splits.items()
                    ],
                    use_container_width=True,
                    hide_index=True,
                )

    # Tactical takeaway
    if stats.batter_edge_score <= 44:
        takeaway = (
            f"<strong>{stats.bowler}</strong> holds a clear upper hand over <strong>{stats.batter}</strong>. "
            f"Introduce {stats.bowler} to build dot-ball pressure and hunt a wicket "
            f"({stats.dismissal_prob_per_12_balls}% risk in the next 12 balls)."
        )
    elif stats.batter_edge_score >= 56:
        takeaway = (
            f"<strong>{stats.batter}</strong> dominates <strong>{stats.bowler}</strong> at a strike rate of "
            f"<strong>{stats.strike_rate:.1f}</strong>. Bowling side should protect boundaries or consider a matchup change."
        )
    else:
        takeaway = (
            f"This contest is finely balanced. Dot-ball control (currently <strong>{stats.dot_pct:.1f}%</strong>) "
            f"and boundary options (<strong>{stats.boundary_pct:.1f}%</strong>) will decide who wins the duel."
        )
    st.markdown(f'<div class="insight-box"><strong>Tactical Takeaway:</strong> {takeaway}</div>', unsafe_allow_html=True)

    # Optional Gemini commentary
    if agent.llm_client is not None:
        with st.spinner("Generating AI Analyst Commentary..."):
            try:
                raw_report = (
                    f"{stats.batter} vs {stats.bowler} ({scope}): "
                    f"{stats.runs} runs off {stats.balls} balls, {stats.dismissals} dismissals ({dismissal_str}), "
                    f"SR {stats.strike_rate:.1f}, Avg {avg_str}, Dot% {stats.dot_pct:.1f}%, "
                    f"Boundary% {stats.boundary_pct:.1f}%, Edge Score {stats.batter_edge_score}/100 ({stats.predicted_winner})."
                )
                prompt = (
                    "You are an expert cricket analyst. Using ONLY the verified stats below "
                    "(do not invent any numbers), write a sharp 3-4 sentence tactical breakdown and prediction.\n\n"
                    + raw_report
                )
                resp = agent.llm_client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=prompt,
                )
                if getattr(resp, "text", None):
                    st.markdown(
                        f'<div class="ai-box"><strong>✨ AI Analyst Commentary:</strong><br>{resp.text.strip()}</div>',
                        unsafe_allow_html=True,
                    )
            except Exception as exc:
                st.warning(f"AI commentary unavailable: {exc}")


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("## ⚙️ Controls")
    dataset_options = _find_local_datasets()
    dataset_options["Built-in sample (demo only)"] = ()

    selected_label = st.selectbox(
        "Active dataset",
        options=list(dataset_options.keys()),
        index=0,
    )
    selected_paths = dataset_options[selected_label]

    with st.expander("🌍 Download Worldwide Data"):
        dl_choice = st.selectbox(
            "Cricsheet archive",
            options=sorted(CRICSHEET_URLS.keys()),
            index=sorted(CRICSHEET_URLS.keys()).index("t20s"),
            format_func=lambda k: k.upper(),
        )
        if st.button("Download Selected", use_container_width=True):
            with st.spinner(f"Downloading {dl_choice.upper()} archive..."):
                try:
                    out_file = download_cricsheet_dataset(dl_choice)
                    st.success(f"Saved `{out_file}`! Select it above.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Download failed: {exc}")
        if st.button("Download ALL (T20I + ODI + Test + IPL)", use_container_width=True):
            with st.spinner("Downloading all historical & current formats from Cricsheet..."):
                try:
                    for key in ("t20s", "odis", "tests", "ipl"):
                        download_cricsheet_dataset(key)
                    st.success("Downloaded T20Is, ODIs, Tests & IPL! Select 'All Downloaded Formats' above.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Download failed: {exc}")

    st.divider()
    user_api_key = st.text_input(
        "🔑 Gemini API Key (optional)",
        type="password",
        placeholder="Paste key for ANY player worldwide",
        help="Enables AI-powered matchup analysis for players not in the loaded CSV, including retired legends.",
    )
    if user_api_key.strip():
        os.environ["GEMINI_API_KEY"] = user_api_key.strip()

    has_key = bool(os.getenv("GEMINI_API_KEY"))

analyzer = load_analyzer(selected_paths)
agent = CricketMatchupAgent(analyzer, use_llm=has_key)

with st.sidebar:
    st.divider()
    st.metric("Batters Loaded", f"{len(analyzer.batters):,}")
    st.metric("Bowlers Loaded", f"{len(analyzer.bowlers):,}")
    if has_key:
        st.success("Gemini AI: ON")
    else:
        st.info("Gemini AI: OFF")
        st.caption("Download Cricsheet data above or paste a Gemini API key to analyze any player worldwide.")


# ---------------------------------------------------------------------------
# Hero Header
# ---------------------------------------------------------------------------

ai_badge_cls = "badge badge-ai-on" if has_key else "badge"
ai_badge_txt = "✨ Gemini AI: ON" if has_key else "📊 Local Stats Mode"
source_txt = selected_label if selected_paths else "Demo Sample"

st.markdown(
    f"""
    <div class="hero-card">
        <div class="hero-title">🏏 Cricket Matchup Prediction Agent</div>
        <div class="hero-subtitle">
            Analyze head-to-head batter vs. bowler duels, phase splits, dismissal risks, and AI-powered predictions.
        </div>
        <div class="badge-row">
            <span class="badge">📁 {source_txt}</span>
            <span class="badge">🏏 {len(analyzer.batters):,} Batters</span>
            <span class="badge">🎯 {len(analyzer.bowlers):,} Bowlers</span>
            <span class="{ai_badge_cls}">{ai_badge_txt}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Main Interactive Tabs
# ---------------------------------------------------------------------------

tab_matchup, tab_scout, tab_chat = st.tabs(
    ["⚔️ Head-to-Head Matchup", "🏆 Scouting Leaderboard", "💬 AI Chat Agent"]
)

# ---- Tab 1: Head-to-Head ----
with tab_matchup:
    st.markdown("#### Select or Type Any Players")
    col_b, col_w = st.columns(2)
    with col_b:
        batter_input = st.text_input(
            "Batter",
            value=st.session_state.get("preset_batter", analyzer.batters[0] if analyzer.batters else ""),
            placeholder="e.g. Virat Kohli, Babar Azam, Travis Head",
        )
    with col_w:
        bowler_input = st.text_input(
            "Bowler",
            value=st.session_state.get("preset_bowler", analyzer.bowlers[0] if analyzer.bowlers else ""),
            placeholder="e.g. Jasprit Bumrah, Mitchell Starc, Rashid Khan",
        )

    fcol1, fcol2 = st.columns(2)
    with fcol1:
        fmt_choice = st.radio("Format", ["All", "T20", "ODI", "Test"], horizontal=True)
    with fcol2:
        phase_choice = st.radio("Phase", ["All", "Powerplay", "Middle", "Death"], horizontal=True)

    st.caption("Quick matchups:")
    qcols = st.columns(4)
    presets = [
        ("Kohli vs Bumrah", "Virat Kohli", "Jasprit Bumrah"),
        ("Rohit vs Rabada", "Rohit Sharma", "Kagiso Rabada"),
        ("Maxwell vs Rashid", "Glenn Maxwell", "Rashid Khan"),
        ("Gill vs Shaheen", "Shubman Gill", "Shaheen Afridi"),
    ]
    run_analysis = False
    for idx, (label, b_name, w_name) in enumerate(presets):
        if qcols[idx].button(label, use_container_width=True):
            st.session_state["preset_batter"] = b_name
            st.session_state["preset_bowler"] = w_name
            batter_input = b_name
            bowler_input = w_name
            run_analysis = True

    if st.button("🚀 Analyze Matchup", type="primary", use_container_width=True):
        run_analysis = True

    if run_analysis and batter_input.strip() and bowler_input.strip():
        sel_fmt = None if fmt_choice == "All" else fmt_choice
        sel_phase = None if phase_choice == "All" else phase_choice
        res = analyzer.get_matchup(batter_input.strip(), bowler_input.strip(), sel_fmt, sel_phase)
        if res:
            render_matchup_visuals(res[0], res[1], res[2], agent)
        elif has_key:
            with st.spinner(f"Searching worldwide insights for {batter_input} vs {bowler_input}..."):
                ai_res = agent._ai_fallback_matchup(batter_input.strip(), bowler_input.strip(), sel_fmt, sel_phase)
            if ai_res:
                st.markdown(ai_res)
            else:
                st.warning("No matchup data returned. Try adjusting filters or checking your API key.")
        else:
            st.warning(
                f"**{batter_input} vs {bowler_input}** was not found in the currently loaded dataset "
                f"({len(analyzer.batters):,} batters, {len(analyzer.bowlers):,} bowlers)."
            )
            st.info(
                "To analyze ANY player in the world: open the left sidebar → click **Download Now** "
                "under *Download Worldwide Data*, **or** paste your **Gemini API Key**."
            )

# ---- Tab 2: Scouting Leaderboard ----
with tab_scout:
    st.markdown("#### Discover Toughest Matchups")
    mode = st.radio(
        "Scouting Mode",
        ["Toughest Bowlers vs a Batter", "Best Batters vs a Bowler"],
        horizontal=True,
    )
    if mode == "Toughest Bowlers vs a Batter":
        pick_batter = st.selectbox("Select Batter", options=analyzer.batters)
        rows = analyzer.top_bowlers_against(pick_batter, limit=10)
        if rows:
            st.bar_chart({r.bowler: r.batter_edge_score for r in rows}, color="#dc2626")
            st.dataframe(
                [
                    {
                        "Bowler": r.bowler,
                        "Runs": r.runs,
                        "Balls": r.balls,
                        "Wickets": r.dismissals,
                        "SR": r.strike_rate,
                        "Dot %": r.dot_pct,
                        "Batter Edge": r.batter_edge_score,
                        "Verdict": r.predicted_winner,
                    }
                    for r in rows
                ],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No bowler matchups found for this batter.")
    else:
        pick_bowler = st.selectbox("Select Bowler", options=analyzer.bowlers)
        rows = analyzer.top_batters_against(pick_bowler, limit=10)
        if rows:
            st.bar_chart({r.batter: r.batter_edge_score for r in rows}, color="#16a34a")
            st.dataframe(
                [
                    {
                        "Batter": r.batter,
                        "Runs": r.runs,
                        "Balls": r.balls,
                        "Wickets": r.dismissals,
                        "SR": r.strike_rate,
                        "Dot %": r.dot_pct,
                        "Batter Edge": r.batter_edge_score,
                        "Verdict": r.predicted_winner,
                    }
                    for r in rows
                ],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No batter matchups found for this bowler.")

# ---- Tab 3: AI Chat Agent ----
with tab_chat:
    st.markdown("#### Ask Anything About Cricket Matchups")
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Ask me about any batter vs. bowler matchup—for example:\n"
                    "- *How does Virat Kohli perform against Jasprit Bumrah in T20?*\n"
                    "- *Who troubles Virat Kohli?*\n"
                    "- *Babar Azam vs Mitchell Starc in ODI* (requires Cricsheet data or Gemini API key)"
                ),
            }
        ]

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    prompt = st.chat_input("Ask about any player matchup...")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Analyzing..."):
                reply = agent.answer(prompt)
            if reply.startswith("=== Matchup Report:") or reply.startswith("Loaded Batters") or reply.startswith("=== T"):
                st.code(reply, language="text")
                st.session_state.messages.append({"role": "assistant", "content": f"```text\n{reply}\n```"})
            else:
                st.markdown(reply)
                st.session_state.messages.append({"role": "assistant", "content": reply})
