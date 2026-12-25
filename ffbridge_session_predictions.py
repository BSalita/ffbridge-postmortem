"""Session predictions and pair rankings for the FFBridge postmortem.

Club rank is the place among pairs at the same club, both directions
together. Predicted club rank is the place of the pair's predicted session
percentage among those pairs. Pairs with the same predicted percentage share
a place. FFBridge ranks most games of one club in a list for each direction:
``Direction_Rank`` of ``Direction_Pairs`` is the place in that list, which is
also ``Global_Scratch_Rank`` there, and the prediction is then placed in the
same list. In a game of many clubs the places are those of one club, the one
where the player of the report sat. ``Global_Scratch_Rank``
and ``Global_Scratch_Pct`` are the published national scratch rank and
percentage from the Elo results, the same figures as
``ffbridge_session_ranking``. Until that build includes the session they fall
back to the Lancelot ranking, which can still change.
``Global_Scratch_Rank_Pred`` is where the predicted percentage would sit among
the other pairs' published percentages in the national field.

Every diff is actual minus predicted: ``Rank_Diff`` is ``Global_Scratch_Rank`` minus
``Global_Scratch_Rank_Pred`` and ``Pct_Diff`` is the published percentage minus the
predicted one.

``Pct_NS_Pred`` is the percentage model's North-South score on the board,
from the deal, the four players' pre-session ratings, and their records
before the session date. East-West receive the complement. Until the Elo
build covers the session, the pre-session ratings are each player's latest
rating before the session date (``prediction_source`` is
``fallback_latest_elo``); the next build switches to the real ones.

``Contract_Pred`` and ``Declarer_Direction_Pred`` are one choice: the
contract that maximizes the contract model's probability times the declarer
model's probability for that contract's declarer.
"""

from __future__ import annotations

import functools
import json
import math
import os
import statistics
import threading
import time
from collections import Counter, OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import polars as pl

import ffbridge_places as places

_HOST_MODELS_DIR = Path(r"E:\bridge\data\ffbridge\SavedModels")
# elo\u.bat publishes the checkpoints to src\data\ffbridge\SavedModels, which
# the container sees in place on the /data mount.
_PUBLISHED_MODELS_DIR = Path("/data/ffbridge/SavedModels")
_ELO_CACHE_DIRS = (
    Path("/data/ffbridge/elo_cache"),
    Path(__file__).resolve().parent.parent / "data" / "ffbridge" / "elo_cache",
    Path(r"E:\bridge\data\ffbridge\elo_cache"),
)
TARGETS = ("Declarer_Direction", "Contract", "Pct_NS")
PLAYER_HISTORY_NAME = "ffbridge_prediction_player_history.parquet"
PAIR_HISTORY_NAME = "ffbridge_prediction_pair_history.parquet"
RANKING_COLUMNS = (
    "Pair",
    "Orientation",
    "Direction_Rank",
    "Direction_Pairs",
    "Club_Rank",
    "Club_Rank_Pred",
    "Club_Rank_Forecast",
    "Global_Scratch_Rank",
    "Global_Scratch_Rank_Pred",
    "Rank_Diff",
    "Global_Scratch_Pct",
    "Global_Scratch_Pct_Pred",
    "Global_Scratch_Pct_Forecast",
    "Pct_Diff",
    "Handicap_Pct",
    "Handicap_Club_Rank",
    "Handicap_Global_Rank",
    "Pct_Pred_SD",
    "Pct_Pred_Low",
    "Pct_Pred_High",
    "Low_Confidence",
    "Min_Prior_Sessions",
    "Pair_Prior_Sessions",
    "Ratings_Age_Days",
    "Boards",
)
# ffbridge_prediction_rank_eval.py, 2026-10-20, 214,092 held-out pair sessions:
# board error SD 0.2717 x widening 1.0455, in percentage points. 1.96 x
# PCT_PRED_SPREAD / sqrt(boards) covered 95.1% of actual session percentages.
PCT_PRED_SPREAD = 28.41
Z95 = 1.959963984540054
LOW_CONFIDENCE_SESSIONS = 20
LOW_CONFIDENCE_PAIR_SESSIONS = 5
STALE_RATINGS_DAYS = 30
PRE_SESSION_SOURCE = "pre_session_elo"
FALLBACK_SOURCE = "fallback_latest_elo"
BOARD_COLUMNS = (
    "Board",
    "Board_Tables",
    "Pair_NS",
    "Pair_EW",
    "Contract",
    "Contract_Pred",
    "Contract_Pred_Tables",
    "Pred_Not_Played_In_Room",
    "Declarer_Direction",
    "Declarer_Direction_Pred",
    "Declarer_Direction_Pred_Tables",
    "Pct_NS",
    "Pct_NS_Pred",
    "Pct_Diff",
)
# Same ordered codes as ffbridge_prediction_data.CT_CODES. The postmortem
# stores the words; the checkpoints were trained on the numbers.
_CT_CODES = {"Pass": 0.0, "Partial": 1.0, "Game": 2.0, "SSlam": 3.0, "GSlam": 4.0}
_PREDICTION_SQL_MARKERS = (
    "pct_ns_pred",
    "contract_pred",
    "declarer_direction_pred",
    "global_scratch_",
    "global_rank",
    "direction_rank",
    "direction_pairs",
    "club_rank",
    "in_ranked_club",
    "rank_diff",
)


def _checkpoints_present(directory: Path) -> bool:
    return any(
        (directory / f"{_model_name(target)}_schema.json").is_file()
        for target in TARGETS
    )


def models_dir() -> Path:
    """First directory that actually contains the club checkpoints.

    A configured path that does not exist is skipped. The container cannot
    see ``E:\\bridge\\data``, so the published /data copy is checked first.
    """
    configured = os.environ.get("FFBRIDGE_SAVED_MODELS")
    candidates = []
    if configured:
        candidates.append(Path(configured))
    candidates.extend((_PUBLISHED_MODELS_DIR, _HOST_MODELS_DIR))
    for directory in candidates:
        if _checkpoints_present(directory):
            return directory
    return Path(configured) if configured else _HOST_MODELS_DIR


def _elo_results_path() -> Optional[Path]:
    configured = os.environ.get("FFBRIDGE_ELO_RESULTS")
    if configured:
        path = Path(configured)
        return path if path.is_file() else None
    found = [
        path
        for directory in _ELO_CACHE_DIRS
        if directory.is_dir()
        for path in directory.glob("*Lancelot_API*.results.parquet")
    ]
    return max(found, key=lambda path: path.stat().st_mtime) if found else None


def _id_token(column: str) -> pl.Expr:
    return (
        pl.col(column)
        .cast(pl.Utf8, strict=False)
        .fill_null("")
        .str.strip_chars()
        .str.replace(r"\.0$", "")
    )


class SessionNotInElo(ValueError):
    """The Elo build does not cover this session yet."""


_LANCELOT_ID_COLUMNS = ("player1_lancelot_id", "player2_lancelot_id")
_ELO_DAY = pl.col("date").cast(pl.Utf8).str.slice(0, 10)


def _lancelot_results() -> pl.LazyFrame:
    path = _elo_results_path()
    if path is None:
        raise FileNotFoundError("FFBridge Elo results parquet was not found")
    results = pl.scan_parquet(path)
    missing = sorted(set(_LANCELOT_ID_COLUMNS) - set(results.collect_schema().names()))
    if missing:
        raise ValueError(f"FFBridge Elo results lack {missing}")
    return results


def _club_code_text(value: Any) -> str:
    text = str(value or "").strip()
    if not text or text.lower() == "null":
        return ""
    if text.endswith(".0"):
        text = text[:-2]
    if text.isdigit():
        return text.lstrip("0") or "0"
    return text


def _parse_iso_date(value: Optional[str]) -> Optional[str]:
    if value is None or not str(value).strip():
        return None
    day = str(value).strip()[:10]
    try:
        datetime.strptime(day, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError("date must be YYYY-MM-DD") from exc
    return day


def resolve_club_session(
    club: str, on_date: Optional[str] = None, available: Optional[Set[str]] = None
) -> Dict[str, Any]:
    """The club's session on ``on_date``, or its latest session when the date is omitted.

    A club code or a club name is accepted. Two sessions on the same day is an
    error; pass ``session_id`` instead of guessing. With ``available`` (session ids
    that have a built postmortem) and no date, the latest session among them; the
    answer then says how many newer sessions have none yet (audit 2026-12-03 F2).
    """
    query = str(club or "").strip()
    if not query:
        raise ValueError("club is required when session_id is omitted")
    day = _parse_iso_date(on_date)
    path = _elo_results_path()
    if path is None:
        raise FileNotFoundError("FFBridge Elo results parquet was not found")
    results = pl.scan_parquet(path)
    names = set(results.collect_schema().names())
    if "tournament_id" not in names or "club_code" not in names or "date" not in names:
        raise ValueError("FFBridge Elo results lack tournament_id, date, or club_code")
    club_code = (
        pl.col("club_code")
        .cast(pl.Utf8, strict=False)
        .fill_null("")
        .str.strip_chars()
        .str.replace(r"\.0$", "")
        .str.replace(r"^0+", "")
    )
    filtered = results.with_columns(club_code.alias("_club"))
    if query.isdigit():
        filtered = filtered.filter(pl.col("_club") == _club_code_text(query))
    elif "club_name" not in names:
        raise ValueError("club must be a club code")
    else:
        filtered = filtered.filter(
            pl.col("club_name").cast(pl.Utf8, strict=False).str.to_lowercase() == query.casefold()
        )
    if day:
        filtered = filtered.filter(_ELO_DAY == day)
    label = (
        pl.col("tournament_name").cast(pl.Utf8)
        if "tournament_name" in names
        else pl.lit(None, dtype=pl.Utf8)
    )
    sessions = (
        filtered.select(
            pl.col("tournament_id").cast(pl.Utf8).alias("session_id"),
            _ELO_DAY.alias("date"),
            label.alias("tournament_name"),
            pl.col("_club").alias("club_code"),
        )
        .unique(subset=["session_id"])
        .sort(["date", "session_id"], descending=True)
        .collect()
    )
    if sessions.is_empty():
        when = f" on {day}" if day else ""
        raise FileNotFoundError(f"No FFBridge session for club {query}{when}")
    if day and sessions.height > 1:
        ids = ", ".join(sessions["session_id"].to_list())
        raise ValueError(
            f"Club {query} has {sessions.height} sessions on {day}: {ids}. Pass session_id."
        )
    clubs = [code for code in sessions["club_code"].unique().to_list() if code]
    if not query.isdigit() and len(clubs) > 1:
        raise ValueError(f"Club name {query!r} matches {sorted(clubs)}. Pass a club code.")
    skipped = 0
    if available is not None and not day:
        built = sessions.filter(pl.col("session_id").is_in(sorted(available)))
        if built.is_empty():
            raise FileNotFoundError(
                f"No session of club {query} has a postmortem yet (its latest is "
                f"{sessions['session_id'][0]} on {sessions['date'][0]}): call ffbridge_postmortem_generate "
                "for a player who played it, then call again."
            )
        skipped = sessions.height - sessions.filter(pl.col("date") <= built["date"][0]).height
        sessions = built
    row = sessions.row(0, named=True)
    found = {
        "session_id": row["session_id"],
        "date": row["date"],
        "club_code": row["club_code"],
        "tournament_name": row["tournament_name"],
    }
    if available is not None and not day:
        found["latest_with_postmortem"] = True
        found["newer_sessions_without_postmortem"] = int(skipped)
    return found


_PUBLISHED_ID_COLUMNS = (
    "player1_id",
    "player2_id",
    "player1_lancelot_id",
    "player2_lancelot_id",
    "player1_license_number",
    "player2_license_number",
)
_PUBLISHED_SCORE_COLUMNS = (
    "National_Scratch_Pct",
    "National_Scratch_Rank",
    "National_Handicap_Pct",
    "National_Handicap_Rank",
    "club_code",
)


def _published_session_actuals(session_id: Any) -> Optional[pl.DataFrame]:
    """Official scratch and handicap figures for one session, or None if unpublished there."""
    path = _elo_results_path()
    if path is None:
        return None
    results = pl.scan_parquet(path)
    names = set(results.collect_schema().names())
    if "tournament_id" not in names or "National_Scratch_Pct" not in names:
        return None
    keep = [
        column
        for column in ("tournament_id", *_PUBLISHED_ID_COLUMNS, *_PUBLISHED_SCORE_COLUMNS)
        if column in names
    ]
    frame = (
        results.filter(pl.col("tournament_id").cast(pl.Utf8) == str(session_id))
        .select(keep)
        .collect()
    )
    if frame.is_empty():
        return None
    return frame


def _id_token_value(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if not text or text.lower() == "null":
        return ""
    if text.endswith(".0"):
        text = text[:-2]
    if text.isdigit():
        return text.lstrip("0") or "0"
    return text


def session_lancelot_ids(session_id: Any) -> set[str]:
    """Lancelot person ids on the published ranking for one session."""
    frame = _published_session_actuals(session_id)
    if frame is None:
        return set()
    found: set[str] = set()
    for column in ("player1_lancelot_id", "player2_lancelot_id"):
        if column not in frame.columns:
            continue
        for value in frame[column].to_list():
            token = _id_token_value(value)
            if token:
                found.add(token)
    return found


def _session_day(results: pl.LazyFrame, session_id: Any, frame: pl.DataFrame) -> str:
    """The session's date from the Elo build, else from the postmortem's Date."""
    day = (
        results.filter(pl.col("tournament_id").cast(pl.Utf8) == str(session_id))
        .select(_ELO_DAY.min())
        .collect()
        .item()
    )
    if day is None and "Date" in frame.columns:
        day = frame.select(pl.col("Date").cast(pl.Utf8).str.slice(0, 10).min()).item()
    if not day:
        raise ValueError(f"Session {session_id} has no date in FFBridge Elo or the postmortem")
    return day


def _attach_prior_sessions(frame: pl.DataFrame, session_id: Any) -> pl.DataFrame:
    """Elo sessions before this session: ``Prior_Sessions_{seat}`` per player and
    ``Pair_Prior_Sessions_{NS|EW}`` for the two partners together.

    Counted on Lancelot ids, the namespace of the postmortem's seat ids. A seat
    or pair with no earlier Elo session gets 0.
    """
    results = _lancelot_results()
    id_columns = _LANCELOT_ID_COLUMNS
    session_day = _session_day(results, session_id, frame)
    prior = results.filter(_ELO_DAY < session_day)
    pair_counts = (
        prior.select(
            _pair_key(pl.col(id_columns[0]), pl.col(id_columns[1])).alias("key"),
            pl.col("tournament_id").cast(pl.Utf8).alias("session"),
        )
        .filter(pl.col("key").is_not_null())
        .group_by("key")
        .agg(pl.col("session").n_unique().cast(pl.Int32).alias("n"))
        .collect()
    )
    pair_lookup = dict(pair_counts.iter_rows())
    frame = frame.with_columns(
        _pair_key(pl.col(f"Player_ID_{a}"), pl.col(f"Player_ID_{b}"))
        .replace_strict(pair_lookup, default=0, return_dtype=pl.Int32)
        .fill_null(0)
        .alias(f"Pair_Prior_Sessions_{a}{b}")
        for a, b in (("N", "S"), ("E", "W"))
    )
    counts = (
        pl.concat(
            [
                prior.select(
                    _id_token(column).alias("id"),
                    pl.col("tournament_id").cast(pl.Utf8).alias("session"),
                )
                for column in id_columns
            ]
        )
        .filter(pl.col("id") != "")
        .group_by("id")
        .agg(pl.col("session").n_unique().cast(pl.Int32).alias("n"))
        .collect()
    )
    lookup = dict(counts.iter_rows())
    return frame.with_columns(
        _id_token(f"Player_ID_{seat}")
        .replace_strict(lookup, default=0, return_dtype=pl.Int32)
        .alias(f"Prior_Sessions_{seat}")
        for seat in "NESW"
    )


def _attach_elo_features(frame: pl.DataFrame, session_id: Any) -> pl.DataFrame:
    """Attach the pre-session seat and pair Elo used by the trained models.

    ``scratch_pair_elo`` is the mean of the two players' *after* ratings, so
    it contains this session's result. The pair rating is the mean of the two
    before ratings instead, as in training.
    """
    path = _elo_results_path()
    if path is None:
        raise FileNotFoundError("FFBridge Elo results parquet was not found")
    required_ids = [f"Player_ID_{seat}" for seat in "NESW"]
    missing = [name for name in required_ids if name not in frame.columns]
    if missing:
        raise ValueError(f"Postmortem is missing player ids required for Elo: {missing}")

    available = set(pl.scan_parquet(path).collect_schema().names())
    # Postmortem seat ids are Lancelot ids. The Elo file's player*_id is a
    # different person id, so a lookup on that column alone misses every seat
    # and the model then sees the training-mean Elo at every table.
    id_pairs = [
        pair
        for pair in (
            ("player1_lancelot_id", "player2_lancelot_id"),
            ("player1_id", "player2_id"),
            ("player1_classic_person_id", "player2_classic_person_id"),
        )
        if pair[0] in available and pair[1] in available
    ]
    if not id_pairs:
        raise ValueError("FFBridge Elo results have no player id columns")
    results = (
        pl.scan_parquet(path)
        .filter(pl.col("tournament_id").cast(pl.Utf8) == str(session_id))
        .select(
            pl.col("player1_scratch_elo_before").cast(pl.Float32).alias("e1"),
            pl.col("player2_scratch_elo_before").cast(pl.Float32).alias("e2"),
            *[_id_token(name).alias(name) for pair in id_pairs for name in pair],
        )
        .with_columns(((pl.col("e1") + pl.col("e2")) / 2.0).alias("pair_elo"))
        .collect()
    )
    if results.is_empty():
        raise SessionNotInElo(f"FFBridge Elo has no pre-session ratings for session {session_id}")

    players = (
        pl.concat(
            [
                results.select(pl.col(column).alias("id"), pl.col(elo).alias("elo"))
                for left, right in id_pairs
                for column, elo in ((left, "e1"), (right, "e2"))
            ]
        )
        .filter(pl.col("id") != "")
        .group_by("id")
        .agg(pl.col("elo").mean())
    )
    player_ratings = dict(players.iter_rows())
    pairs = (
        pl.concat(
            [
                results.select(
                    _pair_key(pl.col(left), pl.col(right)).alias("key"),
                    pl.col("pair_elo"),
                )
                for left, right in id_pairs
            ]
        )
        .filter(pl.col("key").is_not_null())
        .group_by("key")
        .agg(pl.col("pair_elo").mean())
    )
    pair_ratings = dict(pairs.iter_rows())
    out = frame.with_columns(
        *[
            _id_token(f"Player_ID_{seat}")
            .replace_strict(player_ratings, default=None)
            .cast(pl.Float32)
            .alias(f"Elo_{seat}")
            for seat in "NESW"
        ],
        _pair_key(pl.col("Player_ID_N"), pl.col("Player_ID_S"))
        .replace_strict(pair_ratings, default=None)
        .cast(pl.Float32)
        .alias("Elo_NS"),
        _pair_key(pl.col("Player_ID_E"), pl.col("Player_ID_W"))
        .replace_strict(pair_ratings, default=None)
        .cast(pl.Float32)
        .alias("Elo_EW"),
    )
    if all(out[f"Elo_{seat}"].null_count() == out.height for seat in "NESW"):
        raise ValueError(
            f"FFBridge Elo ids did not match the players in session {session_id}"
        )
    return out


def _attach_latest_elo_features(frame: pl.DataFrame, session_id: Any) -> Tuple[pl.DataFrame, str]:
    """Each player's latest scratch rating before the session day, from any club.

    For a session the Elo build does not cover yet. A player's pre-session
    rating is the rating after their previous session, so this differs from
    the real input only by sessions played after the last Elo build.
    ``Ratings_Age_Days_{seat}`` is the session day minus that rating's day.
    Returns the frame and the newest rating day used.
    """
    results = _lancelot_results()
    session_day = _session_day(results, session_id, frame)
    latest = (
        pl.concat(
            [
                results.filter(_ELO_DAY < session_day).select(
                    _id_token(column).alias("id"),
                    _ELO_DAY.alias("day"),
                    pl.col(f"{prefix}_scratch_elo_after").cast(pl.Float32).alias("elo"),
                )
                for column, prefix in zip(_LANCELOT_ID_COLUMNS, ("player1", "player2"))
            ]
        )
        .filter((pl.col("id") != "") & pl.col("elo").is_not_null())
        .group_by("id")
        .agg(pl.col("elo").sort_by("day").last(), pl.col("day").max())
        .collect()
    )
    ratings = dict(zip(latest["id"].to_list(), latest["elo"].to_list()))
    days = dict(zip(latest["id"].to_list(), latest["day"].to_list()))
    session_date = pl.lit(session_day).str.to_date()
    out = frame.with_columns(
        *[
            _id_token(f"Player_ID_{seat}")
            .replace_strict(ratings, default=None, return_dtype=pl.Float32)
            .alias(f"Elo_{seat}")
            for seat in "NESW"
        ],
        *[
            (session_date - _id_token(f"Player_ID_{seat}").replace_strict(days, default=None, return_dtype=pl.Utf8).str.to_date())
            .dt.total_days()
            .cast(pl.Int32)
            .alias(f"Ratings_Age_Days_{seat}")
            for seat in "NESW"
        ],
    )
    if all(out[f"Elo_{seat}"].null_count() == out.height for seat in "NESW"):
        raise ValueError(f"FFBridge Elo has no earlier ratings for the players in session {session_id}")
    out = out.with_columns(
        ((pl.col("Elo_N") + pl.col("Elo_S")) / 2.0).alias("Elo_NS"),
        ((pl.col("Elo_E") + pl.col("Elo_W")) / 2.0).alias("Elo_EW"),
    )
    tokens = {
        token
        for seat in "NESW"
        for token in out.select(_id_token(f"Player_ID_{seat}")).to_series().to_list()
    }
    return out, max(days[token] for token in tokens if token in days)


@functools.lru_cache(maxsize=2)
def _classic_ids(path: Path, modified: float) -> Dict[str, str]:
    """Lancelot person id to the Classic id the history tables are keyed on."""
    scan = pl.scan_parquet(path)
    pairs = (
        pl.concat(
            [
                scan.select(
                    _id_token(f"player{index}_lancelot_id").alias("lancelot"),
                    _id_token(f"player{index}_id").alias("classic"),
                )
                for index in (1, 2)
            ]
        )
        .filter((pl.col("lancelot") != "") & (pl.col("classic") != ""))
        .unique()
        .collect()
    )
    conflicts = pairs.group_by("lancelot").len().filter(pl.col("len") > 1).height
    if conflicts:
        raise ValueError(f"{conflicts} Lancelot ids map to more than one Classic id in {path.name}")
    return dict(pairs.iter_rows())


@functools.lru_cache(maxsize=2)
def _history_tables(directory: Path, modified: Tuple[float, float]) -> Tuple[pl.DataFrame, pl.DataFrame]:
    return (
        pl.read_parquet(directory / PLAYER_HISTORY_NAME),
        pl.read_parquet(directory / PAIR_HISTORY_NAME),
    )


def _add_model_inputs(frame: pl.DataFrame, required: set, directory: Path) -> pl.DataFrame:
    """Suit lengths and player history on a copy used only as model input."""
    from mlBridge.ffbridge_prediction_features import (
        HISTORY_FEATURES,
        SHAPE_FEATURES,
        attach_history,
        shape_features,
    )

    out = frame
    if required & (set(SHAPE_FEATURES) | {"SL_N_Longest"}):
        out = shape_features(out)
    if "SL_N_Longest" in required:
        # Training reads this from the hand file's SL_N_ML_SJ, an integer.
        # The postmortem's SL_N_ML_SJ is the shape string ("4-3-3-3").
        out = out.with_columns(
            pl.max_horizontal(f"SL_N_{suit}" for suit in "SHDC").cast(pl.Float32).alias("SL_N_Longest")
        )
    if required & set(HISTORY_FEATURES):
        elo_path = _elo_results_path()
        if elo_path is None:
            raise FileNotFoundError("FFBridge Elo results parquet was not found")
        classic = _classic_ids(elo_path, elo_path.stat().st_mtime)
        paths = (directory / PLAYER_HISTORY_NAME, directory / PAIR_HISTORY_NAME)
        missing = [path.name for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"History tables not found in {directory}: {missing}")
        players, pairs = _history_tables(directory, tuple(path.stat().st_mtime for path in paths))
        out = out.with_columns(
            _id_token(f"Player_ID_{seat}").replace_strict(classic, default=None).alias(f"_classic_{seat}")
            for seat in "NESW"
        )
        if all(out[f"_classic_{seat}"].null_count() == out.height for seat in "NESW"):
            raise ValueError("No postmortem player id has a Classic id in the Elo results")
        out = attach_history(out, players, pairs, {seat: f"_classic_{seat}" for seat in "NESW"})
    return out


def _schema_classes(schema: Dict[str, Any]) -> List[str]:
    class_to_idx = schema["class_to_idx"]
    return sorted(class_to_idx, key=class_to_idx.get)


def sql_needs_predictions(sql: str) -> bool:
    lowered = sql.lower()
    return any(marker in lowered for marker in _PREDICTION_SQL_MARKERS)


def _model_name(target: str) -> str:
    return f"ffbridge_club_predicted_{target.lower()}_torch_model"


def _dtype_from_schema(dtype_name: str) -> pl.DataType:
    text = str(dtype_name)
    if "Float64" in text:
        return pl.Float64
    if "Float" in text:
        return pl.Float32
    if "UInt" in text:
        return pl.UInt32
    if "Int" in text:
        return pl.Int32
    if "Boolean" in text or "Bool" in text:
        return pl.Boolean
    if "Date" in text:
        return pl.Date
    return pl.Utf8


def _align_features(
    frame: pl.DataFrame,
    feature_dtypes: Dict[str, Any],
    required: List[str],
    scaling_params: Optional[Dict[str, Any]] = None,
) -> pl.DataFrame:
    """Cast model inputs. Contract-type words become the trained numeric codes.

    Missing ratings take the schema mean, as in training. ``Elo_Gap`` is then
    taken from the filled pair ratings, and the ``*_Missing`` flags must
    already be on the frame (see ``_add_elo_missing_flags``).
    """
    # One schema read and one with_columns: the session frame has ~6,800
    # columns, and frame.schema rebuilds it on every call. Each expression
    # reads only its own column, so applying them together is the same.
    schema = frame.schema
    missing = [column for column in required if column != "Elo_Gap" and column not in schema]
    if missing:
        raise ValueError(f"Model input is missing {missing}")
    exprs: List[pl.Expr] = []
    for column in dict.fromkeys(required):
        if column == "Elo_Gap":
            continue
        expected = _dtype_from_schema(str(feature_dtypes.get(column, "Float32")))
        dtype = schema[column]
        if column.startswith("Elo_") and expected in (pl.Float32, pl.Float64):
            mean = (scaling_params or {}).get(column, {}).get("mean")
            if mean is None:
                raise ValueError(f"Model schema has no neutral value for {column}")
            exprs.append(
                pl.col(column)
                .cast(expected, strict=False)
                .fill_null(float(mean))
                .fill_nan(float(mean))
                .alias(column)
            )
            continue
        if expected in (pl.Float32, pl.Float64) and dtype in (pl.Utf8, pl.String):
            exprs.append(
                pl.col(column)
                .cast(pl.Utf8)
                .replace_strict(_CT_CODES, default=None)
                .cast(pl.Float32)
                .fill_null(0.0)
                .alias(column)
            )
            continue
        if dtype != expected and expected == pl.Utf8:
            exprs.append(pl.col(column).cast(pl.Utf8, strict=False))
        elif dtype != expected and expected in (pl.Float32, pl.Float64) and dtype.is_numeric():
            exprs.append(pl.col(column).cast(expected))
    aligned = frame.with_columns(exprs) if exprs else frame
    if "Elo_Gap" in required:
        if "Elo_NS" not in required or "Elo_EW" not in required:
            raise ValueError("Model uses Elo_Gap without Elo_NS and Elo_EW")
        expected = _dtype_from_schema(str(feature_dtypes.get("Elo_Gap", "Float32")))
        aligned = aligned.with_columns(
            (pl.col("Elo_NS") - pl.col("Elo_EW")).cast(expected).alias("Elo_Gap")
        )
    return aligned


def _add_elo_missing_flags(frame: pl.DataFrame) -> pl.DataFrame:
    """1.0 where a pair rating is missing, taken before any fill."""
    return frame.with_columns(
        pl.col(f"Elo_{pair}").is_null().cast(pl.Float32).alias(f"Elo_{pair}_Missing")
        for pair in ("NS", "EW")
    )


def _predict_targets(
    frame: pl.DataFrame,
    session_id: Any = None,
) -> Tuple[pl.DataFrame, Optional[str]]:
    """Add model outputs. Missing checkpoints leave the prediction columns null."""
    directory = models_dir()
    missing = [
        target
        for target in TARGETS
        if not (directory / f"{_model_name(target)}_schema.json").is_file()
    ]
    out = frame
    if missing:
        warning = (
            f"Prediction models not found in {directory} "
            f"({', '.join(missing)}). Rankings use published scores only."
        )
        return _null_prediction_columns(out), warning
    schemas = {
        target: json.loads(
            (directory / f"{_model_name(target)}_schema.json").read_text(encoding="utf-8")
        )
        for target in TARGETS
    }
    requires_elo = any(
        str(name).startswith("Elo_")
        for schema in schemas.values()
        for name in schema.get("numerical_feature_cols") or []
    )
    elo_columns = {f"Elo_{seat}" for seat in "NESW"} | {"Elo_NS", "Elo_EW"}
    if requires_elo and not elo_columns.issubset(out.columns):
        try:
            out = _attach_elo_features(out, session_id).with_columns(
                pl.lit(PRE_SESSION_SOURCE).alias("Prediction_Source"),
                pl.lit(None, dtype=pl.Utf8).alias("Ratings_As_Of"),
            )
        except SessionNotInElo:
            try:
                out, ratings_as_of = _attach_latest_elo_features(out, session_id)
            except Exception as exc:
                return _null_prediction_columns(out), f"Prediction Elo unavailable: {exc}"
            out = out.with_columns(
                pl.lit(FALLBACK_SOURCE).alias("Prediction_Source"),
                pl.lit(ratings_as_of).alias("Ratings_As_Of"),
            )
        except Exception as exc:
            return _null_prediction_columns(out), f"Prediction Elo unavailable: {exc}"
    if requires_elo:
        out = _add_elo_missing_flags(out)
    try:
        from mlBridge.ffbridge_prediction_features import (
            FFBRIDGE_DECLARER_WEIGHT,
            joint_contract_and_declarer,
        )
        from mlBridge.mlBridgeAiLib import predict_model
    except Exception as exc:
        return _null_prediction_columns(out), f"Prediction library unavailable: {exc}"

    all_required = {
        str(name)
        for schema in schemas.values()
        for name in (schema.get("numerical_feature_cols") or []) + (schema.get("categorical_feature_cols") or [])
    }
    try:
        model_input = _add_model_inputs(out, all_required, directory)
    except Exception as exc:
        return _null_prediction_columns(out), f"Prediction features unavailable: {exc}"

    warnings: List[str] = []
    probabilities: Dict[str, Any] = {}
    for target in TARGETS:
        schema = schemas[target]
        feature_dtypes = schema.get("feature_dtypes") or {}
        scaling_params = schema.get("scaling_params") or {}
        required = list(schema.get("numerical_feature_cols") or []) + list(
            schema.get("categorical_feature_cols") or []
        )
        classifier = target != "Pct_NS"
        try:
            aligned = _align_features(model_input, feature_dtypes, required, scaling_params)
            predicted = predict_model(
                directory,
                _model_name(target),
                aligned,
                device="cpu",
                return_probs=classifier,
                strict_validation=False,
                parity_drop_non_finite=False,
            )
        except Exception as exc:
            warnings.append(f"{target}: {exc}")
            continue
        pred_column = f"{target}_Pred"
        if pred_column not in predicted.columns or predicted.height != out.height:
            warnings.append(f"{target}: prediction row count did not match the session")
            continue
        if classifier:
            classes = _schema_classes(schema)
            probabilities[target] = (
                classes,
                predicted[f"{target}_Probs"].list.to_array(len(classes)).to_numpy(),
            )
        if pred_column in out.columns:
            out = out.drop(pred_column)
        out = out.hstack(predicted.select(pred_column))
    if "Contract" in probabilities and "Declarer_Direction" in probabilities:
        contracts, directions = joint_contract_and_declarer(
            *probabilities["Contract"],
            *probabilities["Declarer_Direction"],
            declarer_weight=FFBRIDGE_DECLARER_WEIGHT,
        )
        out = out.with_columns(
            pl.Series("Contract_Pred", contracts, dtype=pl.Utf8),
            pl.Series("Declarer_Direction_Pred", directions, dtype=pl.Utf8),
        )
    out = _assign_ns_prediction(out)
    warning = "; ".join(warnings) if warnings else None
    return out, warning


def _null_prediction_columns(frame: pl.DataFrame) -> pl.DataFrame:
    columns = {
        "Declarer_Direction_Pred": pl.Utf8,
        "Contract_Pred": pl.Utf8,
        "Pct_NS_Pred": pl.Float64,
        "Pct_Diff": pl.Float64,
    }
    exprs = [
        pl.lit(None).cast(dtype).alias(name)
        for name, dtype in columns.items()
        if name not in frame.columns
    ]
    return frame.with_columns(exprs) if exprs else frame


def _assign_ns_prediction(frame: pl.DataFrame) -> pl.DataFrame:
    """Use the NS percentage model as is.

    The scores are national percentages, and clubs often seat their stronger
    pairs in one direction. Centering per board or per session forces the NS
    and EW lines to the same average and ranked 2026 club sessions worse.
    """
    if "Pct_NS_Pred" not in frame.columns:
        return _null_prediction_columns(frame)
    prediction = pl.col("Pct_NS_Pred").cast(pl.Float64, strict=False).clip(0.0, 1.0)
    actual = (
        pl.col("Pct_NS").cast(pl.Float64, strict=False)
        if "Pct_NS" in frame.columns
        else pl.lit(None, dtype=pl.Float64)
    )
    return frame.with_columns(
        prediction.alias("Pct_NS_Pred"),
        (actual - prediction).alias("Pct_Diff"),
    )


_SCORE_COLUMNS = ("sessionScore", "session_score", "percentage")


def _ranking_frame(payload: Any) -> Optional[pl.DataFrame]:
    if isinstance(payload, dict):
        payload = payload.get("items") or payload.get("ranking") or [payload]
    if not payload:
        return None
    return pl.json_normalize(payload, separator="_", infer_schema_length=None)


def ranking_is_published(ranking: Optional[pl.DataFrame]) -> bool:
    """FFBridge lists every pair at 0% and 1st place until it publishes results."""
    if ranking is None or ranking.is_empty():
        return False
    score_col = _first_present(ranking, _SCORE_COLUMNS)
    if score_col is None:
        return False
    scores = ranking[score_col].cast(pl.Float64, strict=False).fill_null(0.0)
    return bool((scores != 0.0).any())


def _fetch_ranking(session_id: Any) -> Any:
    import mlBridge.mlBridgeFFLib as mlBridgeFFLib

    return mlBridgeFFLib.lancelot_get(f"results/sessions/{int(session_id)}/ranking")


# Sessions read from an organizer's website before ffbridge.fr publishes them
# get ids from here up (Bridge+ 900_000_000 + tournament, BridgeInterNet
# 920_000_000 + date). FFBridge has no ranking for them.
ORGANIZER_SESSION_ID_MIN = 900_000_000


def is_organizer_session_id(session_id: Any) -> bool:
    return int(session_id) >= ORGANIZER_SESSION_ID_MIN


def load_ranking(session_id: Any, cache_dir: Path) -> Tuple[Optional[pl.DataFrame], Optional[str]]:
    """The national ranking and a warning when FFBridge has not published it.

    A ranking cached before publication is downloaded again, and the cache is
    rewritten once the published scores arrive.
    """
    path = Path(cache_dir) / "rankings" / f"{session_id}.json"
    if is_organizer_session_id(session_id):
        # Written from the organizer's pages when the session was built
        # (BridgeInterNet); FFBridge has nothing under this id.
        ranking = _ranking_frame(json.loads(path.read_text(encoding="utf-8"))) if path.is_file() else None
        if ranking_is_published(ranking):
            return ranking, None
        return None, (
            "Results come from the organizer's website until FFBridge publishes this session, "
            "and it has no ranking, so actual percentages and ranks are not shown."
        )
    if path.is_file():
        ranking = _ranking_frame(json.loads(path.read_text(encoding="utf-8")))
        if ranking_is_published(ranking):
            return ranking, None
    payload = _fetch_ranking(session_id)
    ranking = _ranking_frame(payload)
    if not ranking_is_published(ranking):
        return None, (
            f"FFBridge has not published results for session {session_id} yet, "
            "so actual percentages and ranks are not shown."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return ranking, None


def _text(column: str) -> pl.Expr:
    return pl.col(column).cast(pl.Utf8)


def _first_present(frame: pl.DataFrame, names: Tuple[str, ...]) -> Optional[str]:
    for name in names:
        if name in frame.columns:
            return name
    return None


def _canonical_key(left: Any, right: Any) -> Optional[str]:
    """Order-independent id pair. Empty when either player id is missing."""
    def token(value: Any) -> str:
        if value is None:
            return ""
        text = str(value).strip()
        if text.endswith(".0"):
            text = text[:-2]
        return text

    first, second = token(left), token(right)
    if not first or not second:
        return None
    return first + "|" + second if first <= second else second + "|" + first


def _pair_key(left: pl.Expr, right: pl.Expr) -> pl.Expr:
    def token(expr: pl.Expr) -> pl.Expr:
        return (
            expr.cast(pl.Utf8, strict=False)
            .fill_null("")
            .str.strip_chars()
            .str.replace(r"\.0$", "")
        )

    first, second = token(left), token(right)
    combined = (
        pl.when(first <= second)
        .then(first + pl.lit("|") + second)
        .otherwise(second + pl.lit("|") + first)
    )
    return pl.when((first == "") | (second == "")).then(pl.lit(None)).otherwise(combined)


def _pair_label(
    section: pl.Expr,
    table: pl.Expr,
    left: pl.Expr,
    right: pl.Expr,
    direction: pl.Expr | None = None,
) -> pl.Expr:
    """``A1-NS - North - South``. Direction keeps NS and EW pair 1 distinct."""
    ident = pl.coalesce([section.fill_null(""), pl.lit("")]) + table.cast(pl.Utf8)
    if direction is not None:
        way = direction.cast(pl.Utf8).fill_null("").str.replace("EO", "EW")
        ident = pl.when(way == "").then(ident).otherwise(ident + pl.lit("-") + way)
    return (
        ident
        + pl.lit(" - ")
        + left.fill_null("")
        + pl.lit(" - ")
        + right.fill_null("")
    )


def _rank_against(score: Optional[float], field: List[float]) -> Optional[int]:
    if score is None:
        return None
    better = sum(1 for other in field if other > score)
    return better + 1


def _mean(values: List[Optional[float]]) -> Optional[float]:
    clean = [float(value) for value in values if value is not None]
    if not clean:
        return None
    return sum(clean) / len(clean)


def _prediction_spread(
    pred_pct: float,
    boards: Optional[int],
    min_prior_sessions: Optional[int],
    pair_prior_sessions: Optional[int] = None,
    ratings_age_days: Optional[int] = None,
) -> Dict[str, Any]:
    """SD and 95% range of a predicted session percentage, and the low-confidence flag.

    Low confidence: either player has fewer than 20 earlier sessions, the pair
    fewer than 5 together, or fallback ratings are more than 30 days old.
    """
    out: Dict[str, Any] = {
        "Low_Confidence": None
        if min_prior_sessions is None
        else (
            int(min_prior_sessions) < LOW_CONFIDENCE_SESSIONS
            or (pair_prior_sessions is not None and int(pair_prior_sessions) < LOW_CONFIDENCE_PAIR_SESSIONS)
            or (ratings_age_days is not None and int(ratings_age_days) > STALE_RATINGS_DAYS)
        ),
    }
    if not boards:
        return {**out, "Pct_Pred_SD": None, "Pct_Pred_Low": None, "Pct_Pred_High": None}
    sd = PCT_PRED_SPREAD / math.sqrt(int(boards))
    return {
        **out,
        "Pct_Pred_SD": round(sd, 2),
        "Pct_Pred_Low": round(max(0.0, pred_pct - Z95 * sd), 2),
        "Pct_Pred_High": round(min(100.0, pred_pct + Z95 * sd), 2),
    }


def _published_identity_keys(row: Dict[str, Any]) -> List[str]:
    lefts = [
        row.get(name)
        for name in ("player1_id", "player1_lancelot_id", "player1_license_number")
    ]
    rights = [
        row.get(name)
        for name in ("player2_id", "player2_lancelot_id", "player2_license_number")
    ]
    keys: List[str] = []
    seen: set[str] = set()
    for left in lefts:
        for right in rights:
            key = _canonical_key(left, right)
            if key and key not in seen:
                seen.add(key)
                keys.append(key)
    return keys


def _number_or_none(value: Any, *, digits: Optional[int] = None) -> Optional[float]:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:
        return None
    if digits is None:
        return number
    return round(number, digits)


def _overlay_published_actuals(official: pl.DataFrame, session_id: Any) -> pl.DataFrame:
    """Replace Lancelot session scores with the Elo results the session ranking uses.

    An unpublished Lancelot placeholder is left alone. A pair the Elo build
    does not contain keeps the Lancelot figure.
    """
    if official.is_empty() or "Left_Id" not in official.columns:
        return official
    published = _published_session_actuals(session_id)
    if published is None or published.is_empty():
        return official
    has_rank = "National_Scratch_Rank" in published.columns
    has_handicap = "National_Handicap_Pct" in published.columns
    has_handicap_rank = "National_Handicap_Rank" in published.columns
    by_key: Dict[str, Dict[str, Any]] = {}
    for row in published.to_dicts():
        scores = {
            "Global_Scratch_Pct": _number_or_none(row.get("National_Scratch_Pct"), digits=2),
            "Global_Scratch_Rank": (
                None
                if not has_rank or _number_or_none(row.get("National_Scratch_Rank")) is None
                else int(row.get("National_Scratch_Rank"))
            ),
            "Handicap_Pct": (
                _number_or_none(row.get("National_Handicap_Pct"), digits=2) if has_handicap else None
            ),
            "Handicap_Global_Rank": (
                None
                if not has_handicap_rank or _number_or_none(row.get("National_Handicap_Rank")) is None
                else int(row.get("National_Handicap_Rank"))
            ),
            "matched_handicap": has_handicap,
        }
        for key in _published_identity_keys(row):
            by_key[key] = scores
    rows: List[Dict[str, Any]] = []
    for raw in official.to_dicts():
        hit = by_key.get(_canonical_key(raw.get("Left_Id"), raw.get("Right_Id")) or "")
        if hit is not None and hit["Global_Scratch_Pct"] is not None:
            raw["Global_Scratch_Pct"] = hit["Global_Scratch_Pct"]
            raw["Global_Scratch_Rank"] = hit["Global_Scratch_Rank"]
            if hit["matched_handicap"]:
                raw["Handicap_Pct"] = hit["Handicap_Pct"]
                raw["Handicap_Global_Rank"] = hit["Handicap_Global_Rank"]
        rows.append(raw)
    return pl.DataFrame(rows, schema=official.schema)


def archive_club_codes(frame: pl.DataFrame, session_id: Any) -> List[str]:
    """Club codes of the pairs in a session archive, from the published ranking; the club with the most pairs first."""
    published = _published_session_actuals(session_id)
    if published is None or "club_code" not in published.columns:
        return []
    seat_ids = {
        _id_token_value(value)
        for seat in "NESW"
        if f"Player_ID_{seat}" in frame.columns
        for value in frame[f"Player_ID_{seat}"].to_list()
    }
    seat_ids.discard("")
    if not seat_ids:
        return []
    counts: Counter = Counter()
    id_columns = [
        column
        for column in ("player1_lancelot_id", "player2_lancelot_id", "player1_id", "player2_id")
        if column in published.columns
    ]
    for row in published.to_dicts():
        tokens = {_id_token_value(row.get(column)) for column in id_columns}
        if tokens & seat_ids:
            code = _club_code_text(row.get("club_code"))
            if code:
                counts[code] += 1
    return [code for code, _ in counts.most_common()]


def ranked_clubs(ranking: Optional[pl.DataFrame]) -> List[str]:
    """The clubs that FFBridge's ranking names. It does so in the games of many clubs, not in those of one."""
    official = _official_pairs(ranking)
    return [] if official.is_empty() else official["Club"].drop_nulls().unique().sort().to_list()


def player_club(boards: pl.DataFrame, ranking: Optional[pl.DataFrame]) -> Optional[str]:
    """The club where the player of the report sat: where the ranking lists the pairs at the player's tables.

    Counted by pairs, because a player can be listed at two clubs. None for boards
    without a player, and when the ranking names none of these pairs or no clubs.
    """
    official = _official_pairs(ranking)
    if official.is_empty() or "Boards_I_Played" not in boards.columns:
        return None
    own_tables = boards.filter(pl.col("Boards_I_Played"))
    seated = pl.concat([
        own_tables.select(_pair_key(pl.col(f"Player_ID_{one}"), pl.col(f"Player_ID_{other}")).alias("_pair_key"))
        for one, other in ("NS", "EW")
    ]).unique()
    listed = official.with_columns(_pair_key(pl.col("Left_Id"), pl.col("Right_Id")).alias("_pair_key")).join(seated, on="_pair_key")
    clubs = Counter(listed["Club"].drop_nulls().to_list())
    return clubs.most_common(1)[0][0] if clubs else None


def ranking_rows(
    boards: pl.DataFrame,
    ranking: Optional[pl.DataFrame],
    session_id: Any = None,
    club: Optional[str] = None,
) -> pl.DataFrame:
    """One row per ranked pair of one club: club ranks, then global ranks, then percentages.

    ``club`` is a club of the ranking; without it, the one with the most pairs on
    these boards. The actual percentages and ranks are scratch, like the
    predictions. In a handicapped session FFBridge's published figures follow as
    Handicap_*.
    """
    official = _official_pairs(ranking)
    if session_id is not None:
        official = _overlay_published_actuals(official, session_id)
    predicted = _predicted_pair_scores(boards)
    if official.is_empty() and predicted.is_empty():
        return pl.DataFrame({name: [] for name in RANKING_COLUMNS})

    rows: List[Dict[str, Any]] = []
    home_club = None
    if official.height:
        officials = official.to_dicts()
        matches = [_match_prediction(predicted, raw) for raw in officials]
        # A row from another club can still match by table number when its
        # player ids are missing.
        matched_clubs = Counter(raw.get("Club") for raw, pred in zip(officials, matches) if pred is not None)
        home_club = club or (matched_clubs.most_common(1)[0][0] if matched_clubs else None)
        for raw, pred in zip(officials, matches):
            if raw.get("Club") != home_club:
                pred = None
            raw["Global_Scratch_Pct_Pred"] = None if pred is None else pred.get("Global_Scratch_Pct_Pred")
            raw["Boards"] = None if pred is None else pred.get("Boards")
            for name in ("Min_Prior_Sessions", "Pair_Prior_Sessions", "Ratings_Age_Days", "Elo_A", "Elo_B"):
                raw[name] = None if pred is None else pred.get(name)
            if pred is not None and pred.get("Pair"):
                raw["Pair"] = pred["Pair"]
            rows.append(raw)
    else:
        for raw in predicted.unique(["Section", "Orientation", "Table"], keep="first", maintain_order=True).to_dicts():
            raw["Global_Scratch_Rank"] = None
            raw["Club"] = raw.get("Section") or ""
            raw["Global_Scratch_Pct"] = None
            rows.append(raw)

    club_groups: Dict[str, List[Dict[str, Any]]] = {}
    for raw in rows:
        club_groups.setdefault(str(raw.get("Club")), []).append(raw)
    for club_rows in club_groups.values():
        for pct_name, rank_name, club_rank_name in (
            ("Global_Scratch_Pct", "Global_Scratch_Rank", "Club_Rank"),
            ("Handicap_Pct", "Handicap_Global_Rank", "Handicap_Club_Rank"),
        ):
            _rank_club(club_rows, pct_name, rank_name, club_rank_name)

    for raw in rows:
        pred_score = raw.get("Global_Scratch_Pct_Pred")
        if pred_score is None:
            raw["Club_Rank_Pred"] = None
        else:
            # Rank the displayed percentage. Smaller leftovers from playing a
            # slightly different set of the same deals must not become a
            # distinct place for every table.
            shown = round(float(pred_score), 2)
            club_pred_field = [
                round(float(item["Global_Scratch_Pct_Pred"]), 2)
                for item in club_groups.get(str(raw.get("Club")), [])
                if item.get("Global_Scratch_Pct_Pred") is not None
            ]
            raw["Club_Rank_Pred"] = _rank_against(shown, club_pred_field)
        if pred_score is None:
            raw["Global_Scratch_Rank_Pred"] = None
            raw["Rank_Diff"] = None
            raw["Pct_Diff"] = None
            raw.update(_prediction_spread(0.0, None, None))
            continue
        pred_score = float(pred_score)
        published_others = [
            float(item["Global_Scratch_Pct"])
            for item in rows
            if item is not raw and item.get("Global_Scratch_Pct") is not None
            and (raw.get("Direction_Rank") is None or item["Orientation"] == raw["Orientation"])
        ]
        # With no published field there is nothing to place the prediction
        # in; ranking it against itself would put every pair first.
        raw["Global_Scratch_Rank_Pred"] = (
            _rank_against(pred_score, [pred_score, *published_others])
            if published_others
            else None
        )
        official_rank = raw.get("Global_Scratch_Rank")
        raw["Rank_Diff"] = (
            None if official_rank is None or raw["Global_Scratch_Rank_Pred"] is None
            else int(official_rank) - int(raw["Global_Scratch_Rank_Pred"])
        )
        actual = raw.get("Global_Scratch_Pct")
        raw["Pct_Diff"] = None if actual is None else round(float(actual) - pred_score, 2)
        raw["Global_Scratch_Pct_Pred"] = round(pred_score, 2)
        raw.update(
            _prediction_spread(
                pred_score,
                raw.get("Boards"),
                raw.get("Min_Prior_Sessions"),
                raw.get("Pair_Prior_Sessions"),
                raw.get("Ratings_Age_Days"),
            )
        )

    for club_rows in club_groups.values():
        _attach_field_forecast(club_rows)

    # Other clubs were needed to rank against the national field, but the
    # table lists only one club's pairs.
    if home_club is not None:
        rows = [raw for raw in rows if raw.get("Club") == home_club]
    ranked = pl.DataFrame(rows, infer_schema_length=None) if rows else pl.DataFrame({name: [] for name in RANKING_COLUMNS})
    for name in (*RANKING_COLUMNS, "Section", "Table", "Club"):
        if name not in ranked.columns:
            ranked = ranked.with_columns(pl.lit(None).alias(name))
    ordered = [
        name
        for name in (*RANKING_COLUMNS, "Section", "Table", "Club", "Left_Id", "Right_Id")
        if name in ranked.columns
    ]
    return ranked.select(ordered).sort(
        ["Club_Rank", "Global_Scratch_Rank", "Club_Rank_Pred"],
        nulls_last=True,
    )


def _rank_club(club_rows: List[Dict[str, Any]], pct_name: str, rank_name: str, club_rank_name: str) -> None:
    """The place of every pair among all pairs of the club, as ffbridge_places counts it."""
    two_lists = any(raw.get("Direction_Rank") is not None for raw in club_rows)
    pairs = {
        id(raw): places.Pair(float(raw[pct_name]), raw.get(rank_name), raw.get("Orientation"))
        for raw in club_rows
        if raw.get(pct_name) is not None
    }
    for raw in club_rows:
        pair = pairs.get(id(raw))
        raw[club_rank_name] = None if pair is None else places.overall(pair, pairs.values(), two_lists)


def _attach_field_forecast(club_rows: List[Dict[str, Any]]) -> None:
    """Pre-game forecast: Global_Scratch_Pct_Forecast and Club_Rank_Forecast.

    The same Elo-only forecast as before play (ffbridge_entries_forecast),
    now with seating known: a pair's rating is the mean of its two players'
    pre-session scratch Elo, and the percentage is 50 + PCT_PER_ELO times its
    gap to the average of the club's pairs in the same direction. An unrated
    player counts at the median rating of the club's rated players. No deal
    is used, which is what separates it from Global_Scratch_Pct_Pred. The
    rank is taken among the club's pairs, like Club_Rank.
    """
    from ffbridge_entries_forecast import PCT_PER_ELO

    rated = [
        float(value)
        for raw in club_rows
        for value in (raw.get("Elo_A"), raw.get("Elo_B"))
        if value is not None
    ]
    if not rated:
        for raw in club_rows:
            raw["Global_Scratch_Pct_Forecast"] = None
            raw["Club_Rank_Forecast"] = None
        return
    median = float(statistics.median(rated))
    pair_elo: Dict[int, float] = {}
    for raw in club_rows:
        players = [raw.get("Elo_A"), raw.get("Elo_B")]
        pair_elo[id(raw)] = statistics.fmean([median if value is None else float(value) for value in players])
    for orientation in {raw.get("Orientation") for raw in club_rows}:
        side = [raw for raw in club_rows if raw.get("Orientation") == orientation]
        field = statistics.fmean([pair_elo[id(raw)] for raw in side])
        for raw in side:
            raw["Global_Scratch_Pct_Forecast"] = round(50.0 + PCT_PER_ELO * (pair_elo[id(raw)] - field), 2)
    shown = [raw["Global_Scratch_Pct_Forecast"] for raw in club_rows]
    for raw in club_rows:
        raw["Club_Rank_Forecast"] = _rank_against(raw["Global_Scratch_Pct_Forecast"], shown)


def _official_pairs(ranking: Optional[pl.DataFrame]) -> pl.DataFrame:
    if ranking is None or ranking.is_empty():
        return pl.DataFrame()
    score_col = _first_present(ranking, ("sessionScore", "session_score", "percentage"))
    rank_col = _first_present(ranking, ("rank", "general_rank", "generalRank"))
    club_col = _first_present(ranking, ("simultaneousId", "club_code"))
    orientation_col = _first_present(ranking, ("orientation", "team_orientation"))
    table_col = _first_present(ranking, ("tableNumber", "team_startTableNumber", "table_number"))
    section_col = _first_present(ranking, ("section", "team_section"))
    if score_col is None or orientation_col is None or table_col is None:
        return pl.DataFrame()
    first_left = _first_present(ranking, ("team_player1_firstName", "team_player1_firstname"))
    last_left = _first_present(ranking, ("team_player1_lastName", "team_player1_lastname"))
    first_right = _first_present(ranking, ("team_player2_firstName", "team_player2_firstname"))
    last_right = _first_present(ranking, ("team_player2_lastName", "team_player2_lastname"))
    left = (
        (pl.col(first_left).fill_null("") + pl.lit(" ") + pl.col(last_left).fill_null("")).str.strip_chars()
        if first_left and last_left
        else pl.lit("")
    )
    right = (
        (pl.col(first_right).fill_null("") + pl.lit(" ") + pl.col(last_right).fill_null("")).str.strip_chars()
        if first_right and last_right
        else pl.lit("")
    )
    section = pl.col(section_col).cast(pl.Utf8) if section_col else pl.lit("")
    table = pl.col(table_col).cast(pl.Utf8)
    id_left = _first_present(ranking, ("team_player1_id", "player1_id"))
    id_right = _first_present(ranking, ("team_player2_id", "player2_id"))
    left_id = pl.col(id_left).cast(pl.Utf8) if id_left else pl.lit(None).cast(pl.Utf8)
    right_id = pl.col(id_right).cast(pl.Utf8) if id_right else pl.lit(None).cast(pl.Utf8)
    score = pl.col(score_col).cast(pl.Float64, strict=False)
    rank = pl.col(rank_col).cast(pl.Int64, strict=False) if rank_col else pl.lit(None).cast(pl.Int64)
    direction = pl.col(orientation_col).cast(pl.Utf8)
    two_lists = rank_col is not None and places.by_direction(
        places.Pair(*row) for row in ranking.select(score, rank, direction).rows()
    )
    # In a handicapped session sessionScore and rank include the IV bonus
    # (totalBonus, percentage points) and the predictions do not.
    bonus_col = _first_present(ranking, ("totalBonus",))
    unbonused_col = _first_present(ranking, ("totalScoreWithoutHandicap",))
    unbonused = (
        pl.col(unbonused_col).cast(pl.Float64, strict=False) if unbonused_col else pl.lit(None, dtype=pl.Float64)
    )
    bonus = pl.col(bonus_col).cast(pl.Float64, strict=False) if bonus_col else pl.lit(None, dtype=pl.Float64)
    handicapped = ranking.select(
        ((bonus.fill_null(0.0) > 0.0) | unbonused.is_not_null()).any()
    ).item()
    if handicapped:
        scratch = pl.coalesce([unbonused, score - bonus]).round(2)
        unbonused_rank_col = _first_present(ranking, ("rankWithoutHandicap",))
        order = scratch.rank("min", descending=True)
        scratch_rank = pl.coalesce([
            pl.col(unbonused_rank_col).cast(pl.Int64, strict=False) if unbonused_rank_col else pl.lit(None).cast(pl.Int64),
            (order.over(direction) if two_lists else order).cast(pl.Int64),
        ])
        handicap, handicap_rank = score, rank
    else:
        scratch, scratch_rank = score, rank
        handicap, handicap_rank = pl.lit(None, dtype=pl.Float64), pl.lit(None).cast(pl.Int64)
    return ranking.select(
        _pair_label(section, table, left, right, pl.col(orientation_col)).alias("Pair"),
        direction.alias("Orientation"),
        (rank if two_lists else pl.lit(None, dtype=pl.Int64)).alias("Direction_Rank"),
        (pl.len().over(direction).cast(pl.Int64) if two_lists else pl.lit(None, dtype=pl.Int64)).alias("Direction_Pairs"),
        scratch.alias("Global_Scratch_Pct"),
        scratch_rank.alias("Global_Scratch_Rank"),
        handicap.alias("Handicap_Pct"),
        handicap_rank.alias("Handicap_Global_Rank"),
        (pl.col(club_col).cast(pl.Utf8) if club_col else pl.lit("")).alias("Club"),
        section.alias("Section"),
        table.alias("Table"),
        left_id.alias("Left_Id"),
        right_id.alias("Right_Id"),
    )


def _predicted_pair_scores(boards: pl.DataFrame) -> pl.DataFrame:
    """One predicted session percentage per pair.

    North-South get the mean of ``Pct_NS_Pred``. East-West get the complement,
    which is their score on the same deals.
    """
    frames = []
    for orientation, number_col, name_a, name_b, pct_expr in (
        ("NS", "Pair_Number_NS", "Player_Name_N", "Player_Name_S", pl.col("Pct_NS_Pred")),
        ("EW", "Pair_Number_EW", "Player_Name_E", "Player_Name_W", 1.0 - pl.col("Pct_NS_Pred")),
    ):
        if number_col not in boards.columns:
            continue
        section_col = "section_name" if "section_name" in boards.columns else (
            "Section_Name" if "Section_Name" in boards.columns else None
        )
        section = pl.col(section_col).cast(pl.Utf8) if section_col else pl.lit("")
        left = pl.col(name_a) if name_a in boards.columns else pl.lit("")
        right = pl.col(name_b) if name_b in boards.columns else pl.lit("")
        id_a, id_b = ("Player_ID_N", "Player_ID_S") if orientation == "NS" else ("Player_ID_E", "Player_ID_W")
        pred = pct_expr if "Pct_NS_Pred" in boards.columns else pl.lit(None, dtype=pl.Float64)
        seat_a, seat_b = id_a[-1], id_b[-1]
        prior = (
            pl.min_horizontal(pl.col(f"Prior_Sessions_{seat_a}"), pl.col(f"Prior_Sessions_{seat_b}"))
            if f"Prior_Sessions_{seat_a}" in boards.columns
            else pl.lit(None, dtype=pl.Int32)
        )
        pair_prior_col = f"Pair_Prior_Sessions_{orientation}"
        pair_prior = pl.col(pair_prior_col) if pair_prior_col in boards.columns else pl.lit(None, dtype=pl.Int32)
        age = (
            pl.max_horizontal(pl.col(f"Ratings_Age_Days_{seat_a}"), pl.col(f"Ratings_Age_Days_{seat_b}"))
            if f"Ratings_Age_Days_{seat_a}" in boards.columns
            else pl.lit(None, dtype=pl.Int32)
        )
        pair_key = (
            _pair_key(pl.col(id_a), pl.col(id_b))
            if id_a in boards.columns and id_b in boards.columns
            else pl.lit(None).cast(pl.Utf8)
        )
        elo_a = pl.col(f"Elo_{seat_a}") if f"Elo_{seat_a}" in boards.columns else pl.lit(None, dtype=pl.Float64)
        elo_b = pl.col(f"Elo_{seat_b}") if f"Elo_{seat_b}" in boards.columns else pl.lit(None, dtype=pl.Float64)
        work = boards.with_columns(
            elo_a.cast(pl.Float64).alias("_elo_a"),
            elo_b.cast(pl.Float64).alias("_elo_b"),
            section.fill_null("").alias("Section"),
            pl.col(number_col).cast(pl.Utf8).alias("Table"),
            pred.alias("_pred"),
            left.alias("_left"),
            right.alias("_right"),
            pair_key.alias("Pair_Key"),
            prior.cast(pl.Int32).alias("_prior"),
            pair_prior.cast(pl.Int32).alias("_pair_prior"),
            age.cast(pl.Int32).alias("_age"),
        )
        piece = (
            work.group_by(["Section", "Table", "Pair_Key"])
            .agg(
                pl.col("_pred").mean().alias("_pred"),
                pl.len().alias("Boards"),
                pl.col("_left").drop_nulls().first().alias("_left"),
                pl.col("_right").drop_nulls().first().alias("_right"),
                pl.col("_prior").min().alias("Min_Prior_Sessions"),
                pl.col("_pair_prior").min().alias("Pair_Prior_Sessions"),
                pl.col("_age").max().alias("Ratings_Age_Days"),
                pl.col("_elo_a").drop_nulls().first().alias("Elo_A"),
                pl.col("_elo_b").drop_nulls().first().alias("Elo_B"),
            )
            .with_columns(
                pl.lit(orientation).alias("Orientation"),
                _pair_label(
                    pl.col("Section"), pl.col("Table"), pl.col("_left"), pl.col("_right"), pl.lit(orientation)
                ).alias("Pair"),
                (pl.col("_pred") * 100.0).alias("Global_Scratch_Pct_Pred"),
            )
            .select(
                "Pair", "Orientation", "Section", "Table", "Pair_Key",
                "Global_Scratch_Pct_Pred", "Boards", "Min_Prior_Sessions",
                "Pair_Prior_Sessions", "Ratings_Age_Days", "Elo_A", "Elo_B",
            )
        )
        frames.append(piece)
    if not frames:
        return pl.DataFrame()
    return pl.concat(frames, how="diagonal_relaxed")


def _match_prediction(predicted: pl.DataFrame, official: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if predicted.is_empty():
        return None
    key = _canonical_key(official.get("Left_Id"), official.get("Right_Id"))
    if key and "Pair_Key" in predicted.columns:
        matched = predicted.filter(
            (pl.col("Orientation") == official.get("Orientation"))
            & (pl.col("Pair_Key") == key)
        )
        if not matched.is_empty():
            return matched.to_dicts()[0]
        # The national ranking contains the same table numbers at many clubs.
        # When player ids are available, a failed id match means this is not
        # the club represented by the postmortem; table number must not attach
        # that club's prediction to an unrelated pair elsewhere.
        return None
    same_table = predicted.filter(
        (pl.col("Orientation") == official.get("Orientation"))
        & (pl.col("Table") == str(official.get("Table")))
        & (pl.col("Section").fill_null("") == str(official.get("Section") or ""))
    )
    if same_table.is_empty():
        same_table = predicted.filter(
            (pl.col("Orientation") == official.get("Orientation"))
            & (pl.col("Table") == str(official.get("Table")))
        )
    # The same table number is used at every club. Attaching an arbitrary
    # match would give another club's prediction to this pair.
    if same_table.height != 1:
        return None
    return same_table.to_dicts()[0]


def board_prediction_rows(boards: pl.DataFrame) -> pl.DataFrame:
    frame = boards
    if "Declarer_Direction" not in frame.columns and "Declarer" in frame.columns:
        frame = frame.with_columns(pl.col("Declarer").cast(pl.Utf8).alias("Declarer_Direction"))
    for name, dtype in (
        ("Contract_Pred", pl.Utf8),
        ("Declarer_Direction_Pred", pl.Utf8),
        ("Pct_NS_Pred", pl.Float64),
        ("Pct_Diff", pl.Float64),
    ):
        if name not in frame.columns:
            frame = frame.with_columns(pl.lit(None).cast(dtype).alias(name))
    section_col = next((name for name in ("section_name", "Section_Name") if name in frame.columns), None)
    section = pl.col(section_col) if section_col else pl.lit("")
    pair_ns = _pair_label(
        section.cast(pl.Utf8),
        pl.col("Pair_Number_NS").cast(pl.Utf8) if "Pair_Number_NS" in frame.columns else pl.lit(""),
        pl.col("Player_Name_N") if "Player_Name_N" in frame.columns else pl.lit(""),
        pl.col("Player_Name_S") if "Player_Name_S" in frame.columns else pl.lit(""),
        pl.lit("NS"),
    )
    pair_ew = _pair_label(
        section.cast(pl.Utf8),
        pl.col("Pair_Number_EW").cast(pl.Utf8) if "Pair_Number_EW" in frame.columns else pl.lit(""),
        pl.col("Player_Name_E") if "Player_Name_E" in frame.columns else pl.lit(""),
        pl.col("Player_Name_W") if "Player_Name_W" in frame.columns else pl.lit(""),
        pl.lit("EW"),
    )
    selected = frame.with_columns(pair_ns.alias("Pair_NS"), pair_ew.alias("Pair_EW"))
    keep = [name for name in BOARD_COLUMNS if name in selected.columns]
    if "Board" in selected.columns:
        selected = selected.sort("Board")
    return selected.select(keep)


def _file_built_at(path: Optional[Path]) -> Optional[str]:
    if path is None or not path.is_file():
        return None
    return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")


def prediction_provenance(directory: Path) -> Dict[str, Any]:
    """UTC build times of every artifact the predictions depend on.

    The checkpoints and history tables are rebuilt by the nightly training
    run, so the same session can be predicted differently from one day to
    the next. ``model_version`` is the newest checkpoint time.
    ``contract_selection`` and ``declarer_weight`` are the inference rule
    that turns the two models into one contract. They are not in the
    checkpoint, so a new rule can change predictions while
    ``model_version`` stays the same.
    """
    from mlBridge.ffbridge_prediction_features import (
        CONTRACT_SELECTION,
        FFBRIDGE_DECLARER_WEIGHT,
    )

    models = {target: _file_built_at(directory / f"{_model_name(target)}.pth") for target in TARGETS}
    stamps = [stamp for stamp in models.values() if stamp]
    return {
        "model_version": max(stamps) if stamps else None,
        "contract_selection": CONTRACT_SELECTION,
        "declarer_weight": FFBRIDGE_DECLARER_WEIGHT,
        "models_built_at": models,
        "player_history_built_at": _file_built_at(directory / PLAYER_HISTORY_NAME),
        "pair_history_built_at": _file_built_at(directory / PAIR_HISTORY_NAME),
        "elo_results_built_at": _file_built_at(_elo_results_path()),
    }


def apply_session_predictions(
    boards: pl.DataFrame,
    session_id: Any,
    cache_dir: Path,
    club: Optional[str] = None,
) -> Tuple[pl.DataFrame, Dict[str, Any]]:
    """Attach board predictions and broadcast pair ranks onto every board row.

    In a game of many clubs the ranks are those of ``club``; without it, of the
    club where the player sat, and for boards without a player of the club with
    the most pairs. In_Ranked_Club marks its tables.
    """
    from mlBridge.ffbridge_prediction_features import attach_room_counts

    predicted, warning = _predict_targets(boards, session_id)
    if warning is None:
        predicted = _attach_prior_sessions(predicted, session_id)
    if "Declarer_Direction" not in predicted.columns and "Declarer" in predicted.columns:
        predicted = predicted.with_columns(pl.col("Declarer").cast(pl.Utf8).alias("Declarer_Direction"))
    predicted = attach_room_counts(predicted, ("Board",))
    source = ratings_as_of = None
    if "Prediction_Source" in predicted.columns and predicted.height:
        source = predicted["Prediction_Source"][0]
        ratings_as_of = predicted["Ratings_As_Of"][0]
    fallback_note = (
        f"Session {session_id} is not in the Elo build yet; predictions use each "
        f"player's latest rating through {ratings_as_of}."
        if source == FALLBACK_SOURCE
        else None
    )
    ranking, ranking_warning = load_ranking(session_id, Path(cache_dir))
    clubs = ranked_clubs(ranking)
    many_clubs = len(clubs) > 1
    asked, club = club, club if club in clubs else player_club(predicted, ranking)
    ranks = ranking_rows(predicted, ranking, session_id, club)
    predicted = _broadcast_ranks(predicted, ranks)
    predicted = predicted.with_columns(
        (pl.col("Pair_NS").is_not_null() | pl.col("Pair_EW").is_not_null() if many_clubs else pl.lit(True)).alias("In_Ranked_Club")
    )
    club_note = (
        "FFBridge's ranking of this game does not name the club: the places are those of the club with the most pairs."
        if many_clubs and club is None and (asked or "Boards_I_Played" in predicted.columns)
        else None
    )
    # Actuals come from the Elo results once that build has the session
    # (same figures as ffbridge_session_ranking), else from Lancelot.
    # No published ranking means no actuals are shown at all.
    if ranking is None:
        actuals_source = actuals_built_at = None
    elif _published_session_actuals(session_id) is not None:
        actuals_source = "elo_results"
        actuals_built_at = _file_built_at(_elo_results_path())
    else:
        actuals_source = "lancelot_ranking"
        actuals_built_at = _file_built_at(Path(cache_dir) / "rankings" / f"{session_id}.json")
    info = {
        "warning": " ".join(text for text in (warning, fallback_note, ranking_warning, club_note) if text) or None,
        "prediction_source": source,
        "ratings_as_of": ratings_as_of,
        "models_dir": str(models_dir()),
        "provenance": {
            **prediction_provenance(models_dir()),
            "predicted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "actuals_source": actuals_source,
            "actuals_built_at": actuals_built_at,
        },
        "predictions_available": warning is None and "Pct_NS_Pred" in predicted.columns and predicted["Pct_NS_Pred"].null_count() < predicted.height,
        "results_published": ranking is not None,
        "ranking_pairs": ranks.height,
        "ranks": ranks,
        "club_code": ranks["Club"][0] if many_clubs and ranks["Club"].n_unique() == 1 else None,
    }
    return predicted, info


# apply_session_predictions costs ~2.6 s per session (Elo features, three
# models, rankings). A report and the chat's per-statement SQL ask for the
# same player's session again and again, so the API reuses the result for
# 10 minutes. The key hashes the input frame: another player, or new scores
# for the session, miss. The TTL bounds staleness of live Lancelot rankings
# and nightly model retrains. A frame takes ~10 MB for a club game and up to
# 1.2 GB for a national one, so the cache is limited by size too.
PREDICTION_CACHE_TTL_S = 10 * 60
_PREDICTION_CACHE_MAX = 16
_PREDICTION_CACHE_MAX_BYTES = 1 << 30
_PREDICTION_CACHE: "OrderedDict[Tuple[str, str, Optional[str], int, int], Tuple[float, pl.DataFrame, Dict[str, Any]]]" = OrderedDict()
_PREDICTION_CACHE_LOCK = threading.Lock()


def cached_session_predictions(
    boards: pl.DataFrame,
    session_id: Any,
    cache_dir: Path,
    club: Optional[str] = None,
) -> Tuple[pl.DataFrame, Dict[str, Any]]:
    """apply_session_predictions, reused for PREDICTION_CACHE_TTL_S per input frame and club."""
    key = (str(session_id), str(cache_dir), club, boards.height, int(boards.hash_rows().sum()))
    now = time.monotonic()
    with _PREDICTION_CACHE_LOCK:
        hit = _PREDICTION_CACHE.get(key)
        if hit is not None and now - hit[0] < PREDICTION_CACHE_TTL_S:
            _PREDICTION_CACHE.move_to_end(key)
            return hit[1], hit[2]
    predicted, info = apply_session_predictions(boards, session_id, cache_dir, club)
    with _PREDICTION_CACHE_LOCK:
        _PREDICTION_CACHE.pop(key, None)
        if predicted.estimated_size() <= _PREDICTION_CACHE_MAX_BYTES:
            _PREDICTION_CACHE[key] = (now, predicted, info)
        while (
            len(_PREDICTION_CACHE) > _PREDICTION_CACHE_MAX
            or sum(entry[1].estimated_size() for entry in _PREDICTION_CACHE.values()) > _PREDICTION_CACHE_MAX_BYTES
        ):
            _PREDICTION_CACHE.popitem(last=False)
    return predicted, info


def _broadcast_ranks(boards: pl.DataFrame, ranks: pl.DataFrame) -> pl.DataFrame:
    out = boards
    stale = [
        f"{name}_{orientation}"
        for orientation in ("NS", "EW")
        for name in RANKING_COLUMNS
        if name != "Orientation" and f"{name}_{orientation}" in out.columns
    ]
    if stale:
        out = out.drop(stale)
    section_col = "section_name" if "section_name" in out.columns else (
        "Section_Name" if "Section_Name" in out.columns else None
    )
    id_columns = {"NS": ("Player_ID_N", "Player_ID_S"), "EW": ("Player_ID_E", "Player_ID_W")}
    for orientation, number_col in (("NS", "Pair_Number_NS"), ("EW", "Pair_Number_EW")):
        if number_col not in out.columns or ranks.is_empty():
            continue
        value_columns = [
            pl.col(name).alias(f"{name}_{orientation}")
            for name in RANKING_COLUMNS
            if name != "Orientation"
        ]
        side = ranks.filter(pl.col("Orientation") == orientation)
        has_ids = "Left_Id" in side.columns and "Right_Id" in side.columns
        id_a, id_b = id_columns[orientation]
        if has_ids and id_a in out.columns and id_b in out.columns:
            # A pair that FFBridge lists twice (visitors without a number) has no place of its own.
            side = side.select(
                _pair_key(pl.col("Left_Id"), pl.col("Right_Id")).alias("_pair_key"),
                *value_columns,
            ).unique("_pair_key", keep="none")
            out = out.with_columns(_pair_key(pl.col(id_a), pl.col(id_b)).alias("_pair_key"))
            out = out.join(side, on="_pair_key", how="left").drop("_pair_key")
            continue
        side = side.select(
            pl.col("Section").alias("_section"),
            pl.col("Table").alias("_table"),
            *value_columns,
        )
        counts = side.group_by(["_section", "_table"]).len()
        unique = counts.filter(pl.col("len") == 1).select("_section", "_table")
        side = side.join(unique, on=["_section", "_table"], how="inner")
        out = out.with_columns(
            (pl.col(section_col).cast(pl.Utf8) if section_col else pl.lit("")).alias("_section"),
            pl.col(number_col).cast(pl.Utf8).alias("_table"),
        )
        out = out.join(side, on=["_section", "_table"], how="left").drop("_section", "_table")
    return out


def prediction_payload(
    boards: pl.DataFrame,
    session_id: Any,
    cache_dir: Path,
    *,
    view: str,
    limit: int,
    club: Optional[str] = None,
) -> Dict[str, Any]:
    predicted, info = cached_session_predictions(boards, session_id, cache_dir, club)
    one_club = view == "rankings" or club is not None and club == info["club_code"]  # in a game of many clubs
    if view == "rankings":
        frame = info["ranks"].select(RANKING_COLUMNS)
    else:
        frame = board_prediction_rows(predicted.filter(pl.col("In_Ranked_Club")) if one_club else predicted)
    frame = frame.head(limit)
    club_shown = {"club_code": info["club_code"]} if one_club and info["club_code"] else {}
    return {
        "view": view,
        **club_shown,
        "columns": frame.columns,
        "rows": frame.to_dicts(),
        "row_count": frame.height,
        "predictions_available": info["predictions_available"],
        "prediction_source": info["prediction_source"],
        "ratings_as_of": info["ratings_as_of"],
        "warning": info["warning"],
        "models_dir": info["models_dir"],
        "provenance": info["provenance"],
    }
