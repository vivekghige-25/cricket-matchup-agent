"""
Cricket Matchup Prediction Agent
================================
Analyzes head-to-head batter vs. bowler performance and predicts matchup
outcomes for ANY batter and bowler in the world using:
  1. Real worldwide ball-by-ball data from Cricsheet (free, open CSV/ZIP archives),
  2. Any custom ball-by-ball CSV file or folder of CSVs, and
  3. Optional Gemini AI commentary / fallback (with live web grounding if enabled)
     when a player pair isn't present in your local dataset.

Usage:
    # 1. Download worldwide T20/ODI/Test/IPL data from Cricsheet (one-time)
    python cricket_prediction.py --download t20s
    python cricket_prediction.py --download odis
    python cricket_prediction.py --download ipl
    python cricket_prediction.py --download tests

    # 2. Run interactive agent against downloaded worldwide data
    python cricket_prediction.py --csv data/t20s_male_csv2.zip

    # 3. Direct matchup query
    python cricket_prediction.py --csv data/t20s_male_csv2.zip --batter "Babar Azam" --bowler "Mitchell Starc"

    # 4. Run immediately with built-in demo sample (or Gemini fallback for any player)
    python cricket_prediction.py

Supported CSV formats (auto-detected):
  - Simple CSV: batter, bowler, runs, wicket (optional: dismissal_type, phase, format, venue, date)
  - Cricsheet CSV2: striker, bowler, runs_off_bat, wicket_type, ball, venue, start_date

Optional AI mode (for tactical commentary & any player worldwide):
    pip install google-genai
    $env:GEMINI_API_KEY="your_api_key_here" (PowerShell)
"""

from __future__ import annotations

import argparse
import csv
import io
import math
import os
import re
import urllib.request
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


CRICSHEET_URLS = {
    "t20s": "https://cricsheet.org/downloads/t20s_male_csv2.zip",
    "odis": "https://cricsheet.org/downloads/odis_male_csv2.zip",
    "tests": "https://cricsheet.org/downloads/tests_male_csv2.zip",
    "ipl": "https://cricsheet.org/downloads/ipl_male_csv2.zip",
    "wt20s": "https://cricsheet.org/downloads/t20s_female_csv2.zip",
    "wodis": "https://cricsheet.org/downloads/odis_female_csv2.zip",
}


# ---------------------------------------------------------------------------
# Data Model
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BallEvent:
    batter: str
    bowler: str
    runs: int
    wicket: bool = False
    dismissal_type: str = ""
    phase: str = "Middle"     # Powerplay | Middle | Death
    match_format: str = "T20" # T20 | ODI | Test
    venue: str = ""
    date: str = ""


@dataclass
class MatchupStats:
    batter: str
    bowler: str
    match_format: str | None
    phase: str | None
    balls: int
    runs: int
    dismissals: int
    dots: int
    fours: int
    sixes: int
    strike_rate: float
    average: float | None
    dot_pct: float
    boundary_pct: float
    dismissal_rate_per_over: float
    dismissal_types: dict[str, int]
    batter_edge_score: float       # 0..100 (>50 favors batter, <50 favors bowler)
    predicted_winner: str
    confidence: str                # Low | Medium | High
    projected_runs_per_12_balls: float
    dismissal_prob_per_12_balls: float


# ---------------------------------------------------------------------------
# Illustrative Sample Dataset (replace or extend via --csv)
# ---------------------------------------------------------------------------

def _expand_summary(
    batter: str,
    bowler: str,
    match_format: str,
    phase: str,
    dots: int,
    ones: int,
    twos: int,
    fours: int,
    sixes: int,
    dismissals: list[str],
    venue: str = "",
) -> list[BallEvent]:
    """Expand aggregate ball counts into individual BallEvent rows."""
    events: list[BallEvent] = []
    # Distribute wicket events across dot balls (bowled/lbw/caught)
    wicket_pool = list(dismissals)
    for _ in range(dots):
        if wicket_pool:
            events.append(BallEvent(batter, bowler, 0, True, wicket_pool.pop(0), phase, match_format, venue))
        else:
            events.append(BallEvent(batter, bowler, 0, False, "", phase, match_format, venue))
    for _ in range(ones):
        events.append(BallEvent(batter, bowler, 1, False, "", phase, match_format, venue))
    for _ in range(twos):
        events.append(BallEvent(batter, bowler, 2, False, "", phase, match_format, venue))
    for _ in range(fours):
        events.append(BallEvent(batter, bowler, 4, False, "", phase, match_format, venue))
    for _ in range(sixes):
        events.append(BallEvent(batter, bowler, 6, False, "", phase, match_format, venue))
    # Any remaining dismissals if more wickets than dots
    for kind in wicket_pool:
        events.append(BallEvent(batter, bowler, 0, True, kind, phase, match_format, venue))
    return events


def build_sample_dataset() -> list[BallEvent]:
    """Small illustrative sample dataset for demo/testing purposes."""
    data: list[BallEvent] = []
    # Virat Kohli vs Jasprit Bumrah
    data += _expand_summary("Virat Kohli", "Jasprit Bumrah", "T20", "Powerplay", 14, 10, 2, 4, 0, ["caught"], "Wankhede")
    data += _expand_summary("Virat Kohli", "Jasprit Bumrah", "T20", "Middle", 18, 16, 4, 5, 1, ["caught", "lbw"], "Chinnaswamy")
    data += _expand_summary("Virat Kohli", "Jasprit Bumrah", "T20", "Death", 8, 9, 2, 4, 2, ["caught", "bowled"], "Wankhede")
    # Virat Kohli vs Rashid Khan
    data += _expand_summary("Virat Kohli", "Rashid Khan", "T20", "Middle", 20, 18, 3, 2, 2, ["lbw", "bowled"], "Ahmedabad")
    data += _expand_summary("Virat Kohli", "Rashid Khan", "ODI", "Middle", 26, 20, 4, 3, 0, ["caught"], "Delhi")
    # Virat Kohli vs Kagiso Rabada
    data += _expand_summary("Virat Kohli", "Kagiso Rabada", "T20", "Powerplay", 11, 8, 2, 5, 1, ["caught"], "Mumbai")
    data += _expand_summary("Virat Kohli", "Kagiso Rabada", "ODI", "Middle", 24, 19, 3, 4, 0, ["caught"], "Centurion")
    # Rohit Sharma vs Kagiso Rabada
    data += _expand_summary("Rohit Sharma", "Kagiso Rabada", "T20", "Powerplay", 16, 7, 1, 4, 3, ["caught", "bowled", "caught"], "Mumbai")
    data += _expand_summary("Rohit Sharma", "Kagiso Rabada", "ODI", "Powerplay", 28, 12, 2, 6, 1, ["caught", "lbw"], "Pune")
    # Rohit Sharma vs Jasprit Bumrah
    data += _expand_summary("Rohit Sharma", "Jasprit Bumrah", "T20", "Powerplay", 10, 7, 1, 2, 1, ["caught"], "Wankhede")
    # Rohit Sharma vs Rashid Khan
    data += _expand_summary("Rohit Sharma", "Rashid Khan", "T20", "Middle", 13, 10, 2, 3, 3, ["stumped"], "Ahmedabad")
    # Shubman Gill vs Shaheen Afridi
    data += _expand_summary("Shubman Gill", "Shaheen Afridi", "T20", "Powerplay", 12, 9, 2, 5, 0, ["caught"], "Colombo")
    data += _expand_summary("Shubman Gill", "Shaheen Afridi", "ODI", "Powerplay", 20, 14, 3, 6, 1, ["bowled", "caught"], "Ahmedabad")
    # Glenn Maxwell vs Jasprit Bumrah
    data += _expand_summary("Glenn Maxwell", "Jasprit Bumrah", "T20", "Death", 15, 6, 1, 2, 1, ["bowled", "caught", "caught"], "Melbourne")
    # Glenn Maxwell vs Rashid Khan
    data += _expand_summary("Glenn Maxwell", "Rashid Khan", "T20", "Middle", 11, 8, 2, 4, 4, ["lbw"], "Adelaide")
    return data


def _infer_phase(ball_str: str, match_format: str) -> str:
    """Infer match phase (Powerplay / Middle / Death) from over.ball string."""
    if match_format == "Test":
        return "Test"
    try:
        over = int(float(ball_str))
    except (ValueError, TypeError):
        return "Middle"
    if match_format == "T20":
        if over < 6:
            return "Powerplay"
        if over < 15:
            return "Middle"
        return "Death"
    # ODI
    if over < 10:
        return "Powerplay"
    if over < 40:
        return "Middle"
    return "Death"


def _infer_format_from_name(name: str) -> str:
    low = name.lower()
    if "t20" in low or "ipl" in low or "bbl" in low or "psl" in low or "cpl" in low:
        return "T20"
    if "odi" in low:
        return "ODI"
    if "test" in low:
        return "Test"
    return "T20"


def _parse_csv_stream(stream: io.TextIOBase, default_format: str = "T20") -> list[BallEvent]:
    """Parse either simple CSV or Cricsheet CSV2 format from a text stream."""
    reader = csv.DictReader(stream)
    if not reader.fieldnames:
        return []
    norm_map = {name.strip().lower(): name for name in reader.fieldnames}
    is_cricsheet = "striker" in norm_map and "runs_off_bat" in norm_map

    events: list[BallEvent] = []
    if is_cricsheet:
        for row in reader:
            batter = (row.get(norm_map["striker"]) or "").strip()
            bowler = (row.get(norm_map["bowler"]) or "").strip()
            if not batter or not bowler:
                continue
            # Exclude wides from balls faced by batter
            wides = row.get(norm_map.get("wides", ""), "") if "wides" in norm_map else ""
            if wides and str(wides).strip() not in {"", "0", "0.0"}:
                continue
            try:
                runs = int(float(row.get(norm_map["runs_off_bat"]) or 0))
            except ValueError:
                runs = 0
            dismissal_type = (
                (row.get(norm_map["wicket_type"]) or "").strip()
                if "wicket_type" in norm_map else ""
            )
            # Only credit bowler with bowler-credited dismissals
            non_bowler = {"run out", "retired hurt", "retired out", "obstructing the field", "handled the ball"}
            wicket = bool(dismissal_type) and dismissal_type.lower() not in non_bowler
            ball_str = (row.get(norm_map["ball"]) or "") if "ball" in norm_map else ""
            phase = _infer_phase(ball_str, default_format)
            venue = (row.get(norm_map["venue"]) or "").strip() if "venue" in norm_map else ""
            date = (row.get(norm_map["start_date"]) or "").strip() if "start_date" in norm_map else ""
            events.append(BallEvent(batter, bowler, runs, wicket, dismissal_type, phase, default_format, venue, date))
        return events

    required = {"batter", "bowler", "runs", "wicket"}
    missing = required - set(norm_map.keys())
    if missing:
        raise ValueError(
            f"CSV missing required columns {sorted(missing)}. "
            "Supported formats: simple (batter,bowler,runs,wicket) or Cricsheet CSV2 (striker,bowler,runs_off_bat,...)."
        )

    for row in reader:
        batter = (row[norm_map["batter"]] or "").strip()
        bowler = (row[norm_map["bowler"]] or "").strip()
        if not batter or not bowler:
            continue
        runs = int(float(row[norm_map["runs"]] or 0))
        wicket_raw = str(row[norm_map["wicket"]] or "").strip().lower()
        wicket = wicket_raw in {"1", "true", "yes", "y", "w", "out"}
        dismissal_type = (row[norm_map["dismissal_type"]].strip() if "dismissal_type" in norm_map else "")
        phase = (row[norm_map["phase"]].strip() if "phase" in norm_map else "Middle") or "Middle"
        match_format = (row[norm_map["format"]].strip() if "format" in norm_map else default_format) or default_format
        venue = (row[norm_map["venue"]].strip() if "venue" in norm_map else "")
        date = (row[norm_map["date"]].strip() if "date" in norm_map else "")
        events.append(BallEvent(batter, bowler, runs, wicket, dismissal_type, phase, match_format, venue, date))
    return events


def load_csv_dataset(source_path: str) -> list[BallEvent]:
    """Load ball-by-ball events from a CSV file, a Cricsheet ZIP archive, or a folder of CSVs."""
    path = Path(source_path)
    if not path.exists():
        raise FileNotFoundError(f"Data path not found: {source_path}")

    default_fmt = _infer_format_from_name(path.name)
    events: list[BallEvent] = []

    if path.is_file() and path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path, "r") as zf:
            csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv") and not n.lower().endswith("_info.csv")]
            for name in csv_names:
                with zf.open(name, "r") as raw:
                    text = io.TextIOWrapper(raw, encoding="utf-8-sig", newline="")
                    events.extend(_parse_csv_stream(text, default_fmt))
        return events

    if path.is_dir():
        csv_files = [p for p in sorted(path.glob("*.csv")) if not p.name.lower().endswith("_info.csv")]
        for fpath in csv_files:
            with open(fpath, mode="r", encoding="utf-8-sig", newline="") as f:
                events.extend(_parse_csv_stream(f, _infer_format_from_name(fpath.name)))
        return events

    with open(path, mode="r", encoding="utf-8-sig", newline="") as f:
        events.extend(_parse_csv_stream(f, default_fmt))
    return events


def download_cricsheet_dataset(key: str, dest_dir: str = "data") -> str:
    """Download a free worldwide ball-by-ball archive from Cricsheet."""
    key_low = key.strip().lower()
    if key_low not in CRICSHEET_URLS:
        raise ValueError(f"Unknown dataset '{key}'. Choose from: {', '.join(sorted(CRICSHEET_URLS))}")
    url = CRICSHEET_URLS[key_low]
    out_dir = Path(dest_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / url.rsplit("/", 1)[-1]
    print(f"Downloading {url} -> {out_file} ...")
    urllib.request.urlretrieve(url, out_file)
    print(f"Saved {out_file} ({out_file.stat().st_size / (1024 * 1024):.1f} MB).")
    return str(out_file)


# ---------------------------------------------------------------------------
# Analytics & Prediction Engine
# ---------------------------------------------------------------------------

class MatchupAnalyzer:
    """Computes head-to-head statistics and probabilistic matchup predictions."""

    # Baseline expectations by format (used for Bayesian smoothing)
    FORMAT_BASELINES = {
        "T20": {"sr": 135.0, "wicket_prob": 0.052, "dot_pct": 36.0, "boundary_pct": 16.0},
        "ODI": {"sr": 90.0, "wicket_prob": 0.028, "dot_pct": 50.0, "boundary_pct": 9.0},
        "Test": {"sr": 52.0, "wicket_prob": 0.018, "dot_pct": 72.0, "boundary_pct": 5.5},
    }

    def __init__(self, events: list[BallEvent]) -> None:
        self.events = events
        self.batters = sorted({e.batter for e in events})
        self.bowlers = sorted({e.bowler for e in events})
        self.formats = sorted({e.match_format for e in events})
        self.phases = sorted({e.phase for e in events})

    def resolve_player(self, name: str, pool: list[str]) -> str | None:
        """Smart case-insensitive match supporting both full names and Cricsheet initials.

        Examples:
            "Gautam Gambhir"   -> "G Gambhir"
            "Sachin Tendulkar" -> "SR Tendulkar"
            "Virat Kohli"      -> "V Kohli"
            "MS Dhoni"         -> "MS Dhoni"
            "Jasprit Bumrah"   -> "JJ Bumrah"
            "Shane Warne"      -> "SK Warne"
        """
        query = re.sub(r"\s+", " ", name.strip().lower())
        if not query:
            return None

        # 1. Exact match
        for p in pool:
            if p.lower() == query:
                return p

        # 2. Direct substring match
        for p in pool:
            if query in p.lower():
                return p

        tokens = query.split()
        # 3. All query tokens present in player name
        for p in pool:
            pl = p.lower()
            if all(t in pl for t in tokens):
                return p

        # 4. Cricsheet initial + last-name match (e.g. "gautam gambhir" -> "G Gambhir")
        if len(tokens) >= 2:
            last = tokens[-1]
            first_initial = tokens[0][0]
            all_initials = "".join(t[0] for t in tokens[:-1])
            candidates: list[tuple[int, str]] = []
            for p in pool:
                ptokens = p.lower().split()
                if not ptokens:
                    continue
                if ptokens[-1] != last:
                    continue
                p_given = ptokens[0]
                if p_given == all_initials:
                    candidates.append((3, p))
                elif p_given.startswith(first_initial):
                    candidates.append((2, p))
            if candidates:
                candidates.sort(key=lambda x: x[0], reverse=True)
                return candidates[0][1]

        # 5. Exact surname match fallback (prefer unique match)
        last = tokens[-1]
        last_matches = [p for p in pool if p.lower().split()[-1] == last]
        if len(last_matches) == 1:
            return last_matches[0]

        return None

    def _filter_events(
        self,
        batter: str | None = None,
        bowler: str | None = None,
        match_format: str | None = None,
        phase: str | None = None,
    ) -> list[BallEvent]:
        res = self.events
        if batter:
            res = [e for e in res if e.batter.lower() == batter.lower()]
        if bowler:
            res = [e for e in res if e.bowler.lower() == bowler.lower()]
        if match_format:
            res = [e for e in res if e.match_format.lower() == match_format.lower()]
        if phase:
            res = [e for e in res if e.phase.lower() == phase.lower()]
        return res

    def _compute_stats(
        self,
        batter: str,
        bowler: str,
        events: list[BallEvent],
        match_format: str | None = None,
        phase: str | None = None,
    ) -> MatchupStats:
        balls = len(events)
        runs = sum(e.runs for e in events)
        dismissals = sum(1 for e in events if e.wicket)
        dots = sum(1 for e in events if e.runs == 0)
        fours = sum(1 for e in events if e.runs == 4)
        sixes = sum(1 for e in events if e.runs == 6)

        sr = (runs / balls) * 100.0 if balls else 0.0
        avg = (runs / dismissals) if dismissals else None
        dot_pct = (dots / balls) * 100.0 if balls else 0.0
        boundary_pct = ((fours + sixes) / balls) * 100.0 if balls else 0.0
        dismissal_rate_per_over = (dismissals / balls) * 6.0 if balls else 0.0
        dismissal_types = dict(Counter(e.dismissal_type or "unknown" for e in events if e.wicket))

        # Bayesian smoothing toward format baseline (pseudo-count = 24 balls)
        fmt_key = (match_format or "T20").upper()
        if fmt_key == "TEST":
            fmt_key = "Test"
        base = self.FORMAT_BASELINES.get(fmt_key, self.FORMAT_BASELINES["T20"])
        prior_balls = 24.0

        smoothed_rpb = (runs + (base["sr"] / 100.0) * prior_balls) / (balls + prior_balls)
        smoothed_wpb = (dismissals + base["wicket_prob"] * prior_balls) / (balls + prior_balls)
        smoothed_dot = (dots + (base["dot_pct"] / 100.0) * prior_balls) / (balls + prior_balls)
        smoothed_bnd = ((fours + sixes) + (base["boundary_pct"] / 100.0) * prior_balls) / (balls + prior_balls)

        # Combine relative batter vs. bowler performance into a 0..100 edge score
        sr_z = ((smoothed_rpb * 100.0) - base["sr"]) / max(base["sr"] * 0.30, 1.0)
        wicket_z = (smoothed_wpb - base["wicket_prob"]) / max(base["wicket_prob"] * 0.55, 0.005)
        dot_z = ((smoothed_dot * 100.0) - base["dot_pct"]) / 15.0
        bnd_z = ((smoothed_bnd * 100.0) - base["boundary_pct"]) / 8.0

        logit = 0.45 * sr_z + 0.20 * bnd_z - 0.65 * wicket_z - 0.25 * dot_z
        batter_edge_score = round(100.0 / (1.0 + math.exp(-logit)), 1)

        if batter_edge_score >= 56.0:
            predicted_winner = f"{batter} (batter edge)"
        elif batter_edge_score <= 44.0:
            predicted_winner = f"{bowler} (bowler edge)"
        else:
            predicted_winner = "Even contest"

        if balls >= 50:
            confidence = "High"
        elif balls >= 24:
            confidence = "Medium"
        else:
            confidence = "Low"

        projected_runs_12 = round(smoothed_rpb * 12.0, 1)
        # P(at least 1 dismissal in 12 balls) = 1 - (1 - p)^12
        dismissal_prob_12 = round((1.0 - (1.0 - min(smoothed_wpb, 0.99)) ** 12) * 100.0, 1)

        return MatchupStats(
            batter=batter,
            bowler=bowler,
            match_format=match_format,
            phase=phase,
            balls=balls,
            runs=runs,
            dismissals=dismissals,
            dots=dots,
            fours=fours,
            sixes=sixes,
            strike_rate=round(sr, 1),
            average=round(avg, 1) if avg is not None else None,
            dot_pct=round(dot_pct, 1),
            boundary_pct=round(boundary_pct, 1),
            dismissal_rate_per_over=round(dismissal_rate_per_over, 2),
            dismissal_types=dismissal_types,
            batter_edge_score=batter_edge_score,
            predicted_winner=predicted_winner,
            confidence=confidence,
            projected_runs_per_12_balls=projected_runs_12,
            dismissal_prob_per_12_balls=dismissal_prob_12,
        )

    def get_matchup(
        self,
        batter_name: str,
        bowler_name: str,
        match_format: str | None = None,
        phase: str | None = None,
    ) -> tuple[MatchupStats, dict[str, MatchupStats], dict[str, MatchupStats]] | None:
        """Return overall matchup stats plus phase-wise and format-wise splits."""
        batter = self.resolve_player(batter_name, self.batters)
        bowler = self.resolve_player(bowler_name, self.bowlers)
        if not batter or not bowler:
            return None

        filtered = self._filter_events(batter, bowler, match_format, phase)
        if not filtered:
            return None

        overall = self._compute_stats(batter, bowler, filtered, match_format, phase)

        by_phase: dict[str, list[BallEvent]] = defaultdict(list)
        by_format: dict[str, list[BallEvent]] = defaultdict(list)
        for e in filtered:
            by_phase[e.phase].append(e)
            by_format[e.match_format].append(e)

        phase_splits = {
            p: self._compute_stats(batter, bowler, evs, match_format, p)
            for p, evs in sorted(by_phase.items())
        }
        format_splits = {
            f: self._compute_stats(batter, bowler, evs, f, phase)
            for f, evs in sorted(by_format.items())
        }
        return overall, phase_splits, format_splits

    def top_bowlers_against(self, batter_name: str, limit: int = 5) -> list[MatchupStats]:
        """Rank bowlers who trouble a given batter most (lowest batter edge score)."""
        batter = self.resolve_player(batter_name, self.batters)
        if not batter:
            return []
        results: list[MatchupStats] = []
        for bowler in self.bowlers:
            evs = self._filter_events(batter=batter, bowler=bowler)
            if evs:
                results.append(self._compute_stats(batter, bowler, evs))
        results.sort(key=lambda s: s.batter_edge_score)
        return results[:limit]

    def top_batters_against(self, bowler_name: str, limit: int = 5) -> list[MatchupStats]:
        """Rank batters who perform best against a given bowler (highest batter edge score)."""
        bowler = self.resolve_player(bowler_name, self.bowlers)
        if not bowler:
            return []
        results: list[MatchupStats] = []
        for batter in self.batters:
            evs = self._filter_events(batter=batter, bowler=bowler)
            if evs:
                results.append(self._compute_stats(batter, bowler, evs))
        results.sort(key=lambda s: s.batter_edge_score, reverse=True)
        return results[:limit]


# ---------------------------------------------------------------------------
# AI Agent Layer
# ---------------------------------------------------------------------------

class CricketMatchupAgent:
    """Natural-language agent that routes queries to MatchupAnalyzer."""

    def __init__(self, analyzer: MatchupAnalyzer, use_llm: bool = True) -> None:
        self.analyzer = analyzer
        self.llm_client: Any = None
        if use_llm and os.getenv("GEMINI_API_KEY"):
            try:
                from google import genai  # type: ignore
                self.llm_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
            except Exception:
                self.llm_client = None

    def _detect_format(self, text: str) -> str | None:
        low = text.lower()
        if re.search(r"\bt20\b", low):
            return "T20"
        if re.search(r"\bodi\b", low):
            return "ODI"
        if re.search(r"\btest\b", low):
            return "Test"
        return None

    def _detect_phase(self, text: str) -> str | None:
        low = text.lower()
        if "powerplay" in low or "pp" in low:
            return "Powerplay"
        if "middle" in low:
            return "Middle"
        if "death" in low:
            return "Death"
        return None

    def _find_players_in_text(self, text: str, pool: list[str]) -> list[str]:
        low = text.lower()
        matches: list[tuple[int, str]] = []
        for p in pool:
            pl = p.lower()
            if pl in low:
                matches.append((low.index(pl), p))
            else:
                last = pl.split()[-1]
                m = re.search(rf"\b{re.escape(last)}\b", low)
                if m:
                    matches.append((m.start(), p))
        matches.sort(key=lambda x: x[0])
        seen: set[str] = set()
        ordered: list[str] = []
        for _, p in matches:
            if p not in seen:
                seen.add(p)
                ordered.append(p)
        return ordered

    def format_report(
        self,
        stats: MatchupStats,
        phase_splits: dict[str, MatchupStats],
        format_splits: dict[str, MatchupStats],
    ) -> str:
        avg_str = f"{stats.average:.1f}" if stats.average is not None else "Not Out"
        dismissal_str = (
            ", ".join(f"{k}: {v}" for k, v in stats.dismissal_types.items())
            if stats.dismissal_types else "None"
        )
        scope_parts = [p for p in [stats.match_format, stats.phase] if p]
        scope = " | ".join(scope_parts) if scope_parts else "All formats & phases"

        lines = [
            f"=== Matchup Report: {stats.batter} vs {stats.bowler} ===",
            f"Scope: {scope}",
            "",
            "Head-to-Head Stats:",
            f"  Balls Faced : {stats.balls}",
            f"  Runs Scored : {stats.runs}  (4s: {stats.fours}, 6s: {stats.sixes})",
            f"  Dismissals  : {stats.dismissals}  ({dismissal_str})",
            f"  Strike Rate : {stats.strike_rate:.1f}",
            f"  Average     : {avg_str}",
            f"  Dot Ball %  : {stats.dot_pct:.1f}%",
            f"  Boundary %  : {stats.boundary_pct:.1f}%",
            "",
            "Prediction (Bayesian-smoothed):",
            f"  Edge Score  : {stats.batter_edge_score}/100  (batter > 50, bowler < 50)",
            f"  Outlook     : {stats.predicted_winner}  (Confidence: {stats.confidence})",
            f"  Next 2 Overs: ~{stats.projected_runs_per_12_balls} runs | {stats.dismissal_prob_per_12_balls}% wicket risk",
        ]

        if len(phase_splits) > 1:
            lines.append("")
            lines.append("Phase Breakdown:")
            for p, ps in phase_splits.items():
                lines.append(
                    f"  {p:<10}: {ps.runs} ({ps.balls}) | {ps.dismissals} wkt | SR {ps.strike_rate:.1f} | Edge {ps.batter_edge_score}"
                )

        if len(format_splits) > 1:
            lines.append("")
            lines.append("Format Breakdown:")
            for f, fs in format_splits.items():
                lines.append(
                    f"  {f:<10}: {fs.runs} ({fs.balls}) | {fs.dismissals} wkt | SR {fs.strike_rate:.1f} | Edge {fs.batter_edge_score}"
                )

        # Built-in tactical insight
        lines.append("")
        lines.append("Tactical Takeaway:")
        if stats.batter_edge_score <= 44:
            lines.append(
                f"  {stats.bowler} holds a clear upper hand over {stats.batter}. "
                f"Consider introducing {stats.bowler} early in this matchup to apply dot-ball pressure "
                f"and hunt a wicket ({stats.dismissal_prob_per_12_balls}% chance in 12 balls)."
            )
        elif stats.batter_edge_score >= 56:
            lines.append(
                f"  {stats.batter} has dominated {stats.bowler} at a strike rate of {stats.strike_rate:.1f}. "
                f"The bowling side may want to defend with deeper boundaries or switch to an alternative bowler."
            )
        else:
            lines.append(
                f"  This matchup is finely balanced. Execution on the day—especially dot balls "
                f"(currently {stats.dot_pct:.1f}%) and boundary options ({stats.boundary_pct:.1f}%)—will decide it."
            )

        report = "\n".join(lines)

        if self.llm_client is not None:
            try:
                prompt = (
                    "You are an expert cricket analyst. Using ONLY the verified matchup data below "
                    "(do not invent any numbers), write a concise 3-4 sentence tactical scouting summary "
                    "and prediction.\n\n" + report
                )
                resp = self.llm_client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=prompt,
                )
                if getattr(resp, "text", None):
                    report += "\n\nAI Analyst Commentary:\n" + resp.text.strip()
            except Exception:
                pass

        return report

    def _extract_pair_from_query(self, query: str) -> tuple[str, str] | None:
        """Extract arbitrary 'batter vs bowler' names even if not in local dataset."""
        clean = re.sub(r"\b(in|during|for)\s+(t20s?|odis?|tests?|powerplay|pp|middle|death)(\s+overs?)?\b", "", query, flags=re.IGNORECASE)
        clean = re.sub(r"^(how\s+does|how\s+has|compare|analyze|predict)\s+", "", clean.strip(), flags=re.IGNORECASE)
        clean = clean.rstrip("?.! ").strip()

        patterns = [
            r"^(.+?)\s+(?:vs\.?|versus|v\.?)\s+(.+)$",
            r"^(.+?)\s+(?:perform(?:ed|s)?\s+)?against\s+(.+)$",
            r"^(.+?)\s+facing\s+(.+)$",
        ]
        for pat in patterns:
            m = re.match(pat, clean, flags=re.IGNORECASE)
            if m:
                left = m.group(1).strip(" ,:-")
                right = m.group(2).strip(" ,:-")
                if left and right:
                    return left, right
        return None

    def _ai_fallback_matchup(
        self,
        batter: str,
        bowler: str,
        match_format: str | None = None,
        phase: str | None = None,
    ) -> str | None:
        """Query Gemini (with Google Search grounding if available) for players missing locally."""
        if self.llm_client is None:
            return None
        scope = " ".join(p for p in [match_format, phase] if p) or "all formats"
        prompt = (
            f"Analyze the cricket head-to-head matchup: {batter} (batter) vs {bowler} (bowler) "
            f"in {scope}. Provide:\n"
            "1. Key matchup stats only if verified from search results (otherwise say exact numbers aren't available).\n"
            "2. Tactical strengths & weaknesses (line/length, spin/pace, match phase).\n"
            "3. Matchup edge prediction (who has the upper hand and why).\n"
            "Keep it concise and clearly note that this is AI-assisted analysis outside the local CSV dataset."
        )
        last_error: str | None = None
        try:
            from google.genai import types  # type: ignore
            resp = self.llm_client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config=types.GenerateContentConfig(
                    tools=[types.Tool(google_search=types.GoogleSearch())]
                ),
            )
            if getattr(resp, "text", None):
                return f"=== AI Worldwide Matchup Analysis: {batter} vs {bowler} ===\n\n{resp.text.strip()}"
        except Exception as exc:
            last_error = str(exc)
            try:
                resp = self.llm_client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=prompt,
                )
                if getattr(resp, "text", None):
                    return f"=== AI Worldwide Matchup Analysis: {batter} vs {bowler} ===\n\n{resp.text.strip()}"
            except Exception as exc2:
                last_error = str(exc2)
        if last_error:
            return (
                f"Gemini API error while analyzing {batter} vs {bowler}:\n{last_error}\n\n"
                "Check that your GEMINI_API_KEY is valid and has quota available."
            )
        return None

    def answer(self, query: str) -> str:
        low = query.strip().lower()
        if not low:
            return "Ask about any batter vs. bowler matchup (e.g., 'Babar Azam vs Mitchell Starc in ODI')."

        if low in {"list", "players", "list players", "help"}:
            batter_preview = ", ".join(self.analyzer.batters[:25])
            bowler_preview = ", ".join(self.analyzer.bowlers[:25])
            b_more = f" ... (+{len(self.analyzer.batters) - 25} more)" if len(self.analyzer.batters) > 25 else ""
            w_more = f" ... (+{len(self.analyzer.bowlers) - 25} more)" if len(self.analyzer.bowlers) > 25 else ""
            return (
                f"Loaded Batters ({len(self.analyzer.batters)}): {batter_preview}{b_more}\n"
                f"Loaded Bowlers ({len(self.analyzer.bowlers)}): {bowler_preview}{w_more}\n"
                f"Formats: {', '.join(self.analyzer.formats)} | Phases: {', '.join(self.analyzer.phases)}\n\n"
                "Tip: For all players worldwide, run:\n"
                "  python cricket_prediction.py --download t20s\n"
                "  python cricket_prediction.py --csv data/t20s_male_csv2.zip"
            )

        match_format = self._detect_format(query)
        phase = self._detect_phase(query)
        matched_batters = self._find_players_in_text(query, self.analyzer.batters)
        matched_bowlers = self._find_players_in_text(query, self.analyzer.bowlers)

        if matched_batters and matched_bowlers:
            res = self.analyzer.get_matchup(matched_batters[0], matched_bowlers[0], match_format, phase)
            if res:
                return self.format_report(*res)
            ai_ans = self._ai_fallback_matchup(matched_batters[0], matched_bowlers[0], match_format, phase)
            if ai_ans:
                return ai_ans
            return (
                f"No records found for {matched_batters[0]} vs {matched_bowlers[0]} with the given filters. "
                "Try removing format/phase filters, downloading full Cricsheet data (--download t20s/odis/tests), "
                "or setting GEMINI_API_KEY."
            )

        if matched_batters and ("trouble" in low or "best bowler" in low or "worst" in low or "who" in low):
            rows = self.analyzer.top_bowlers_against(matched_batters[0])
            if not rows:
                return f"No bowler matchups found for {matched_batters[0]}."
            out = [f"=== Toughest Bowlers vs {matched_batters[0]} ==="]
            for r in rows:
                out.append(
                    f"  {r.bowler:<18}: {r.runs} ({r.balls}) | {r.dismissals} wkt | SR {r.strike_rate:.1f} | Edge {r.batter_edge_score}"
                )
            return "\n".join(out)

        if matched_bowlers and ("dominat" in low or "best batter" in low or "against" in low or "who" in low):
            rows = self.analyzer.top_batters_against(matched_bowlers[0])
            if not rows:
                return f"No batter matchups found against {matched_bowlers[0]}."
            out = [f"=== Top Batters vs {matched_bowlers[0]} ==="]
            for r in rows:
                out.append(
                    f"  {r.batter:<18}: {r.runs} ({r.balls}) | {r.dismissals} wkt | SR {r.strike_rate:.1f} | Edge {r.batter_edge_score}"
                )
            return "\n".join(out)

        # Free-form fallback for ANY two players in the world
        pair = self._extract_pair_from_query(query)
        if pair:
            batter_q, bowler_q = pair
            ai_ans = self._ai_fallback_matchup(batter_q, bowler_q, match_format, phase)
            if ai_ans:
                return ai_ans
            return (
                f"'{batter_q}' vs '{bowler_q}' is not in the currently loaded dataset "
                f"({len(self.analyzer.batters)} batters, {len(self.analyzer.bowlers)} bowlers).\n\n"
                "To analyze ANY batter and bowler in the world, do one of the following:\n"
                "  1. Download worldwide ball-by-ball data from Cricsheet:\n"
                "     python cricket_prediction.py --download t20s\n"
                "     python cricket_prediction.py --csv data/t20s_male_csv2.zip\n"
                "  2. Or enable Gemini AI fallback:\n"
                "     pip install google-genai\n"
                "     $env:GEMINI_API_KEY = \"your_api_key_here\""
            )

        return (
            "I couldn't identify both a batter and a bowler in your query.\n"
            "Try a format like: 'Babar Azam vs Mitchell Starc in ODI' or 'players' to inspect loaded data."
        )


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Cricket Matchup Prediction Agent (Worldwide)")
    parser.add_argument(
        "--download",
        choices=sorted(CRICSHEET_URLS.keys()),
        help="Download free worldwide ball-by-ball data from Cricsheet (t20s, odis, tests, ipl, wt20s, wodis)",
    )
    parser.add_argument(
        "--csv",
        help="Path to CSV file, Cricsheet .zip archive, or folder of CSVs (uses built-in sample if omitted)",
    )
    parser.add_argument("--batter", help="Batter name for direct matchup lookup")
    parser.add_argument("--bowler", help="Bowler name for direct matchup lookup")
    parser.add_argument("--format", dest="match_format", help="Filter by format (T20, ODI, Test)")
    parser.add_argument("--phase", help="Filter by phase (Powerplay, Middle, Death)")
    parser.add_argument("--query", help="Single natural-language question")
    parser.add_argument("--no-llm", action="store_true", help="Disable optional Gemini commentary/fallback")
    args = parser.parse_args()

    if args.download:
        downloaded_path = download_cricsheet_dataset(args.download)
        if not args.csv:
            args.csv = downloaded_path

    if args.csv:
        print(f"Loading dataset from {args.csv} (this may take a few seconds for full worldwide archives)...")
        events = load_csv_dataset(args.csv)
    else:
        events = build_sample_dataset()

    analyzer = MatchupAnalyzer(events)
    agent = CricketMatchupAgent(analyzer, use_llm=not args.no_llm)

    if args.batter and args.bowler:
        res = analyzer.get_matchup(args.batter, args.bowler, args.match_format, args.phase)
        if not res:
            ai_ans = agent._ai_fallback_matchup(args.batter, args.bowler, args.match_format, args.phase)
            if ai_ans:
                print(ai_ans)
            else:
                print(f"No matchup data found for {args.batter} vs {args.bowler}.")
            return
        print(agent.format_report(*res))
        return

    if args.query:
        print(agent.answer(args.query))
        return

    print("Cricket Matchup Prediction Agent")
    print(
        f"Loaded {len(events):,} ball-by-ball events | "
        f"{len(analyzer.batters):,} batters | {len(analyzer.bowlers):,} bowlers "
        f"({'source: ' + args.csv if args.csv else 'built-in sample data'})."
    )
    print("Type 'players' to list loaded players, or 'quit' to exit.\n")

    while True:
        try:
            user_input = input("Ask > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if user_input.lower() in {"quit", "exit", "q"}:
            break
        print("\n" + agent.answer(user_input) + "\n")


if __name__ == "__main__":
    main()
