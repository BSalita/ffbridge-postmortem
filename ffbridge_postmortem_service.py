"""Headless access to cached FFBridge postmortem dataframes.

Postmortem parquets (cache/df-{session_id}-{player_id}.parquet) are written by
ffbridge_postmortem_create -- the same Lancelot + augment path Streamlit uses.
This module enumerates those parquets, re-derives the player personalization
columns (Boards_I_Played etc. -- same logic as filter_dataframe in
ffbridge_streamlit.py), and runs DuckDB SQL against the dataframe registered
as 'self'. Generation (list source sessions / write cache) lives in
ffbridge_postmortem_create.py.

Env:
  FFBRIDGE_POSTMORTEM_CACHE_DIR  cache directory (default ./cache next to this file)
"""

import hashlib
import io
import json
import os
import pathlib
import re
import threading
import time
from datetime import date, datetime
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

import polars as pl

import ffbridge_both_ways as both_ways
import ffbridge_deal_check as deal_check
import ffbridge_places as places
import ffbridge_postmortem_archive as archive
import ffbridge_postmortem_create as create
import ffbridge_postmortem_normalized as normalized
import ffbridge_player_game_service as player_games
from mlBridge.mlBridgeApiCommon import run_duckdb_sql     # ffbridge_postmortem_create puts mlBridge on the path

_APP_DIR = pathlib.Path(__file__).resolve().parent
CACHE_DIR = pathlib.Path(os.environ.get("FFBRIDGE_POSTMORTEM_CACHE_DIR", str(_APP_DIR / "cache")))
HIERARCHICAL_DIR = normalized.resolve_hierarchical_dir(CACHE_DIR)

CON_REGISTER_NAME = "self"

# FROM self in any spacing or case, also "self" quoted (audit 2026-12-03 P7: a line break between FROM
# and self made the service prefix a second FROM self and fail).
_READS_SELF = re.compile(r'\bfrom\s+"?' + re.escape(CON_REGISTER_NAME) + r'"?(?![\w])', re.IGNORECASE)

DEFAULT_SQL_ROW_LIMIT = 500
MAX_SQL_ROW_LIMIT = 2000
MAX_SCHEMA_COLUMNS = 1000

# df-{session_id}-{player_id}.parquet. FFBridge (Lancelot) player ids never
# contain dashes, so the player id is the trailing dash-free token.
_CACHE_FILE_RE = re.compile(r"^df-(?P<session_id>.+)-(?P<player_id>[^-]+)\.parquet$")
_live_session_entries: Dict[Tuple[str, str], Dict[str, Any]] = {}
_live_session_entries_lock = threading.Lock()

# (player_direction, pair_direction, partner_direction, opponent_pair_direction)
# ffbridge_streamlit.py keeps directions as seat letters (see filter_dataframe),
# so the SQL macros substitute seat letters here.
_SEAT_TUPLES = (
    ("N", "NS", "S", "EW"),
    ("S", "NS", "N", "EW"),
    ("E", "EW", "W", "NS"),
    ("W", "EW", "E", "NS"),
)

# Default column set for the per-board summary tool; intersected with the
# actual dataframe columns since older caches may predate some augmentations.
BOARD_SUMMARY_COLUMNS = [
    "Board", "Dealer", "Vul", "Contract", "Declarer_Direction", "Declarer_ID", "Declarer_Name",
    "Result", "Tricks", "Score_NS", "Score_EW", "Pct_NS", "Pct_EW",
    "MP_NS", "MP_EW", "MP_Top", "Par_NS", "ParContract",
    "DD_Score_NS", "DD_Score_EW", "EV_Score_NS", "EV_Score_EW",
    "Pair_Number_NS", "Pair_Number_EW", "PBN", "Lead",
]


def _parse_cache_filename(name: str) -> Optional[Dict[str, str]]:
    m = _CACHE_FILE_RE.match(name)
    if m is None:
        return None
    return {"session_id": m.group("session_id"), "player_id": m.group("player_id")}


def stored_player_id(player_id: str, session_id: Optional[str] = None) -> str:
    """The Lancelot id: the only id of a player in the archives and the cache files.

    ``player_id`` may be a license, Lancelot id, or Classic id, with an optional
    ``license:``, ``lancelot:`` or ``classic:`` prefix. The player's other numbers
    are not matched: they can be another player's Lancelot id. A number of two
    players is refused, unless only one of them played ``session_id``. A number
    that can't be looked up is taken as a Lancelot id.

    The players index leaves out who never played a rated game. Such a player's
    number counts too if the hierarchical archive has it as a Lancelot id.
    """
    pid = str(player_id).strip()
    kind, _, number = pid.rpartition(":")
    number = create._norm_digits(number)
    if kind.strip().lower() == "lancelot":
        return number
    try:
        found = create.resolve_player(pid, session_id=session_id).lancelot_id
    except create.PlayerNumberError:
        raise
    except Exception:
        return pid
    if kind or found == number:
        return found
    games = _archived_games(number)
    if not games:
        return found
    if session_id and (str(session_id) in games) != (str(session_id) in _archived_games(found)):
        return number if str(session_id) in games else found
    raise create.PlayerNumberError(
        f"Player identifier {pid!r} is ambiguous; pass one of: "
        f"lancelot:{number}; lancelot:{found}."
    )


def list_cached_postmortems(player_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """Cached postmortems (newest file first), optionally for one player.

    player_id may be a Lancelot person id or an FFBridge license number; both
    resolve to the same cache files when they name the same person.
    """
    out: List[Dict[str, Any]] = []
    if player_id is not None:
        player_id = stored_player_id(player_id)
    if not CACHE_DIR.is_dir():
        return out
    for f in CACHE_DIR.glob("df-*.parquet"):
        parsed = _parse_cache_filename(f.name)
        if parsed is None:
            continue
        if player_id is not None and parsed["player_id"] != player_id:
            continue
        stat = f.stat()
        out.append(
            {
                "player_id": parsed["player_id"],
                "session_id": parsed["session_id"],
                "file": f.name,
                "size_bytes": stat.st_size,
                "cached_at": stat.st_mtime,
            }
        )
    if player_id is None:
        archived = archive.latest_manifest()
    else:
        archived = archive.archived_sessions_for_player([player_id])
    existing = {(row["session_id"], row.get("player_id")) for row in out}
    for row in archived.iter_rows(named=True):
        archive_row = {
            "player_id": player_id,
            "session_id": row["session_id"],
            "file": row["fragment_path"],
            "size_bytes": row.get("size_bytes"),
            "cached_at": row.get("archived_at"),
            "source": "archive",
            "revision": row.get("revision"),
        }
        key = (archive_row["session_id"], archive_row["player_id"])
        if key not in existing:
            out.append(archive_row)
    if player_id is None and HIERARCHICAL_DIR is not None:
        hierarchical = normalized.latest_hierarchical_manifest(HIERARCHICAL_DIR)
        existing_sessions = {row["session_id"] for row in out}
        for row in hierarchical.iter_rows(named=True):
            session_id = str(row["session_id"])
            if session_id in existing_sessions:
                continue
            out.append(
                {
                    "player_id": None,
                    "session_id": session_id,
                    "file": row.get("results_path"),
                    "size_bytes": None,
                    "cached_at": row.get("archived_at"),
                    "source": "hierarchical_archive",
                    "revision": row.get("revision"),
                }
            )
            existing_sessions.add(session_id)
    out.sort(key=lambda d: str(d["cached_at"]), reverse=True)
    return out


def dataset_info() -> Dict[str, Any]:
    cached = list_cached_postmortems()
    return {
        "cache_dir": str(CACHE_DIR),
        "cached_postmortems": len(cached),
        "players": sorted(
            {c["player_id"] for c in cached if c["player_id"] is not None}
        ),
        "archive": archive.archive_info(),
        "recent_boards": _recent_boards_info(),
        "hierarchical_archive": normalized.hierarchical_info(HIERARCHICAL_DIR),
        "generate": {
            "tool": "ffbridge_postmortem_generate",
            "list_source_sessions_tool": "ffbridge_postmortem_list_source_sessions",
            "status_tool": "ffbridge_postmortem_generate_status",
            "player_id": (
                "Lancelot person id, Classic/migration id, or FFBridge license. "
                "Optional explicit prefixes: lancelot:, classic:, license:."
            ),
        },
        "note": (
            "Postmortems are produced on demand by ffbridge_postmortem_generate "
            "(same Lancelot + augment path as Streamlit) and written to this "
            "cache. Archive queries also include recent boards whose session "
            "is not in the historical archive yet. List playable sessions with "
            "ffbridge_postmortem_list_source_sessions. Streamlit "
            "(https://ffbridge.postmortem.chat) reads and writes the same cache. "
            "Session predictions are GET /predictions/boards and "
            "/predictions/rankings with a session_id, or a club and an optional "
            "date (the club's latest session when the date is omitted). "
            "A player_id is not required and nothing is written under a player. "
            "GET /postmortems/{player_id}/predictions/boards and "
            "/postmortems/{player_id}/predictions/rankings still read one "
            "player's cached postmortem. "
            "A brief, full, or predictions report is POST /postmortems/{player_id}/run-group, "
            "then GET /run-group/{job_id}, then GET /run-group/{job_id}/result. "
            "MCP clients call ffbridge_postmortem_report_start, "
            "ffbridge_postmortem_report_status, and "
            "ffbridge_postmortem_report_result. Do not call /sql once per favorite."
        ),
        "group_run": {
            "start": "POST /postmortems/{player_id}/run-group",
            "status": "GET /run-group/{job_id}",
            "result": "GET /run-group/{job_id}/result",
            "mcp_start": "ffbridge_postmortem_report_start",
            "mcp_status": "ffbridge_postmortem_report_status",
            "mcp_result": "ffbridge_postmortem_report_result",
            "groups": "Summarize_Briefly, Summarize, AI_Predictions",
        },
    }


def _recent_boards_info() -> Dict[str, Any]:
    path = pathlib.Path(
        r"e:/bridge/data/ffbridge/recent/ffbridge_boards_recent.parquet"
    )
    sessions = None
    if path.is_file():
        schema = pl.scan_parquet(path).collect_schema()
        if "session_id" in schema.names():
            sessions = (
                pl.scan_parquet(path)
                .select(pl.col("session_id").n_unique())
                .collect()
                .item()
            )
    return {
        "path": str(path) if path.is_file() else None,
        "available": path.is_file(),
        "sessions": sessions,
    }


def resolve_cache_file(player_id: str, session_id: Optional[str] = None) -> pathlib.Path:
    path, _is_archive, _cache_player_id = _resolve_postmortem_file(
        player_id, session_id
    )
    return path


def _resolve_postmortem_file(
    player_id: str,
    session_id: Optional[str] = None,
) -> Tuple[pathlib.Path, bool, Optional[str]]:
    if session_id is not None:
        try:
            return archive.resolve_archived_session(session_id), True, None
        except FileNotFoundError:
            pass
    else:
        indexed = archive.archived_sessions_for_player([stored_player_id(player_id)])
        if indexed.height:
            path = archive.resolve_archive_dir() / indexed["fragment_path"][0]
            if path.is_file():
                return path, True, None
    path = _resolve_cache_file(player_id, session_id)
    parsed = _parse_cache_filename(path.name)
    return path, False, parsed["player_id"] if parsed is not None else None


def _resolve_cache_file(player_id: str, session_id: Optional[str] = None) -> pathlib.Path:
    cached = list_cached_postmortems(player_id)
    if not cached:
        raise FileNotFoundError(
            f"No cached postmortem for player {player_id}. Generate one with "
            f"ffbridge_postmortem_generate(player_id={player_id!r}) "
            f"(optional session_id / date_from / date_to)."
        )
    if session_id is None:
        return CACHE_DIR / cached[0]["file"]  # newest cache file
    for c in cached:
        if c["session_id"] == str(session_id):
            return CACHE_DIR / c["file"]
    raise FileNotFoundError(
        f"No cached postmortem for player {player_id} session {session_id}. "
        f"Cached sessions: {[c['session_id'] for c in cached]}. "
        f"Generate with ffbridge_postmortem_generate(player_id={player_id!r}, "
        f"session_id={session_id!r})."
    )


# Small in-process cache: one postmortem parquet is ~10^4 rows x ~10^3 columns,
# cheap enough to keep a few resident keyed by (path, mtime).
_df_cache: Dict[Tuple[str, float], pl.DataFrame] = {}
_df_cache_lock = threading.Lock()
_DF_CACHE_MAX = 4


def _read_parquet_cached(path: pathlib.Path) -> pl.DataFrame:
    key = (str(path), path.stat().st_mtime)
    with _df_cache_lock:
        if key in _df_cache:
            return _df_cache[key]
    # Cache and flat-archive files written before the deal check lack the flag.
    df = deal_check.ensure_deal_mismatch(pl.read_parquet(path))
    with _df_cache_lock:
        if len(_df_cache) >= _DF_CACHE_MAX:
            _df_cache.pop(next(iter(_df_cache)))
        _df_cache[key] = df
    return df


def imp_notice(frame: pl.DataFrame) -> Optional[str]:
    """English notice for a game whose percentages are empty because it is scored in IMPs."""
    if "Pct_NS" not in frame.columns or not frame["Pct_NS"].is_null().all():
        return None
    return (
        "This game is scored in IMPs, so it has no percentages. "
        "The columns that depend on them are empty."
    )


class PlayerNotInCopy(ValueError):
    """This copy of a session has no result of the requested player."""


def _seats_of(frame: pl.DataFrame, stored_id: str) -> List[str]:
    return [seat for seat in "NESW" if (frame[f"Player_ID_{seat}"].cast(pl.Utf8) == stored_id).any()]


@lru_cache(maxsize=1024)
def _file_leaves_out(path: str, _mtime_ns: int, stored_id: str) -> bool:
    return both_ways.leaves_out(_seats_of(pl.read_parquet(path, columns=[f"Player_ID_{seat}" for seat in "NESW"]), stored_id))


def _left_out(stored_id: str, session_id: str) -> bool:
    """Whether the player gets no report on this game: the seats in the archived copy or in the player's own file."""
    return bool(_games_left_out(stored_id, [str(session_id)]))


def _games_left_out(stored_id: str, session_ids: List[str]) -> set[str]:
    if both_ways.REPORTS_FOR_BOTH_DIRECTIONS or not session_ids:
        return set()
    found = _archived_games(stored_id, both_directions=True).intersection(session_ids)
    for session_id in set(session_ids) - found:
        own = create.cache_parquet_path(session_id, stored_id, CACHE_DIR)
        if own.is_file() and _file_leaves_out(str(own), own.stat().st_mtime_ns, stored_id):
            found.add(session_id)
    return found


# {(player, game): (when FFBridge may be asked again, why there is no result yet)}. A ranking that was read is kept on disk.
_missing_results: Dict[Tuple[str, str], Tuple[float, str]] = {}
_MISSING_RESULT_TTL_S = 60.0


def _pairs(ranking: pl.DataFrame) -> List[places.Pair]:
    return [places.Pair(*row) for row in ranking.select("sessionScore", "rank", "orientation").rows()]


def _official_result(stored_id: str, session_id: str, in_imps: bool) -> Dict[str, Any]:
    """The pair's score over all its boards and its place in FFBridge's own list, or ``missing``: why there is none."""
    import ffbridge_session_predictions as session_predictions

    key = (stored_id, session_id)
    until, missing = _missing_results.get(key, (0.0, ""))
    if until > time.monotonic():
        return {"missing": missing}
    missing = both_ways.UNPUBLISHED
    try:
        ranking, _warning = session_predictions.load_ranking(session_id, CACHE_DIR)
        if ranking is not None:
            own = ranking.filter(
                pl.any_horizontal(
                    pl.col(column).cast(pl.Utf8) == stored_id
                    for column in ("team_player1_id", "team_player2_id")
                    if column in ranking.columns
                )
            )
            if own.height > 1:
                return {"missing": both_ways.SEVERAL_PAIRS}
            pair, *_ = _pairs(own)
            if pair.score is not None:
                return {
                    "percentage": None if in_imps else pair.score,
                    "imps": pair.score if in_imps else None,
                    "place": pair.rank,
                    "pairs": places.list_size(pair, _pairs(ranking)),
                }
    except Exception as exc:  # the sentence is right without the result
        print(f"[ffbridge-postmortem] official result of session {session_id} not read: {exc!r}", flush=True)
        missing = both_ways.UNREAD
    _missing_results[key] = (time.monotonic() + _MISSING_RESULT_TTL_S, missing)
    return {"missing": missing}


def _no_report_answer(result: Dict[str, Any], meta: Dict[str, Any]) -> Dict[str, Any]:
    return {
        **both_ways.sentences(meta["player_name"], result),
        "official_result": None if "missing" in result else result,
        "meta": meta,
        "columns": [],
        "rows": [],
        "row_count": 0,
        "truncated": False,
    }


def _no_report(frame: pl.DataFrame, stored_id: str, session_id: Optional[str], requested_id: str) -> Dict[str, Any]:
    """What the player gets instead of a report; ``frame`` holds the game or only the player's boards."""
    seats = _seats_of(frame, stored_id)
    names, partners = [], set()
    for seat in seats:
        rows = frame.filter(pl.col(f"Player_ID_{seat}").cast(pl.Utf8) == stored_id)
        partner = "NESW"[("NESW".index(seat) + 2) % 4]
        names += rows[f"Player_Name_{seat}"].drop_nulls().to_list()[:1]
        partners.update(rows.select(pl.col(f"Player_ID_{partner}").cast(pl.Utf8), f"Player_Name_{partner}").unique().rows())
    partner_id, partner_name = next(iter(partners)) if len(partners) == 1 else (None, None)
    result = {"missing": both_ways.UNREAD}
    if session_id is not None:
        result = _official_result(stored_id, str(session_id), imp_notice(frame) is not None)
    return _no_report_answer(
        result,
        {
            "player_id": str(requested_id),
            "matched_player_id": stored_id,
            "player_name": names[0] if names else None,
            "partner_id": partner_id,
            "partner_name": partner_name,
            "game_date": str(frame["Date"].first())[:10],
            "session_id": None if session_id is None else str(session_id),
        },
    )


def _no_report_from_copy(player_id: str, stored_id: str, session_id: str) -> Dict[str, Any]:
    """The answer for a player who gets no report, from the copy that shows both directions."""
    columns = [*(f"Player_{kind}_{seat}" for kind in ("ID", "Name") for seat in "NESW"), "Date", "Pct_NS", "Pct_EW"]
    if session_id in _archived_games(stored_id, both_directions=True):
        frame = normalized.normalized_player_report(
            HIERARCHICAL_DIR, session_id=session_id, player_ids=[stored_id], columns=columns
        )
    else:
        frame = pl.read_parquet(create.cache_parquet_path(session_id, stored_id, CACHE_DIR), columns=columns)
    return _no_report(create.without_imp_percentages(frame), stored_id, session_id, player_id)


def refuse_both_directions(player_id: str, session_id: str) -> None:
    """Raise NoReport with the player's answer when there is no report on this game for the player."""
    stored_id = stored_player_id(player_id, session_id)
    if _left_out(stored_id, session_id):
        raise both_ways.NoReport(_no_report_from_copy(player_id, stored_id, str(session_id)))
    if session_id in _live_left_out(stored_id):
        answer = _live_games[stored_id, session_id][1]
        raise both_ways.NoReport({**answer, "meta": {**answer["meta"], "player_id": str(player_id)}})


def mark_left_out(rows: List[Dict[str, Any]], player_id: str) -> List[Dict[str, Any]]:
    """The rows of a player's list of games; one that the player gets no report on says why."""
    stored_id = stored_player_id(player_id)
    left_out = _games_left_out(stored_id, [str(row["session_id"]) for row in rows]) | _live_left_out(stored_id)
    return [{**row, **both_ways.LISTED} if str(row["session_id"]) in left_out else row for row in rows]


# The latest games that no copy is there of yet, by the seats on FFBridge: {(player, game): (when to
# look again, what the player gets instead of a report, or None if there will be a report)}.
_live_games: Dict[Tuple[str, str], Tuple[float, Optional[Dict[str, Any]]]] = {}
_LIVE_GAME_TTL_S = 600.0


def _live_left_out(stored_id: str) -> set[str]:
    if both_ways.REPORTS_FOR_BOTH_DIRECTIONS:
        return set()
    return {game for (player, game), (_until, answer) in list(_live_games.items()) if player == stored_id and answer}


def _live_game_left_out(game: Dict[str, Any], stored_id: str) -> bool:
    """Like ``_left_out`` for a game that no copy is there of yet: one request for the pair's own boards."""
    session_id = str(game["session_id"])
    if both_ways.REPORTS_FOR_BOTH_DIRECTIONS or not game.get("team_id"):
        return False
    now = time.monotonic()
    until, answer = _live_games.get((stored_id, session_id), (0.0, None))
    if answer is None and until > now:
        return False
    if answer is None:
        if session_id in _archived_games(stored_id) or create.cache_parquet_path(session_id, stored_id, CACHE_DIR).is_file():
            return False
        for key, (until, known) in list(_live_games.items()):
            if known is None and until < now:
                _live_games.pop(key, None)
        if not both_ways.leaves_out(_live_seats(int(game["team_id"]), session_id, stored_id)):
            _live_games[stored_id, session_id] = (now + _LIVE_GAME_TTL_S, None)
            return False
    # The result can change until FFBridge has the scores of every club.
    result = _latest_result(game)
    if answer is None or "missing" not in result:
        answer = _no_report_answer(
            result,
            {
                "player_id": f"lancelot:{stored_id}",
                "matched_player_id": stored_id,
                "player_name": game["player_name"],
                "partner_id": None,
                "partner_name": game["partner_name"],
                "game_date": game["date"],
                "session_id": session_id,
            },
        )
        _live_games[stored_id, session_id] = (now, answer)
    return True


def _live_seats(team_id: int, session_id: str, stored_id: str) -> List[str]:
    """The player's seat on each board that FFBridge lists for the pair; empty if they can't be read."""
    names = {"N": "northPlayer", "E": "eastPlayer", "S": "southPlayer", "W": "westPlayer"}
    try:
        boards = create.mlBridgeFFLib.get_team_session_scores(team_id, int(session_id), timeout=10)
        lineups = [board.get("lineup") or {} for board in boards]
    except Exception as exc:  # the result is shown without the reason
        print(f"[ffbridge-postmortem] seats of session {session_id} not read: {exc!r}", flush=True)
        return []
    return [seat for lineup in lineups for seat, name in names.items() if _lineup_seat_ids(lineup, name)[0] == stored_id]


def _latest_result(game: Dict[str, Any]) -> Dict[str, Any]:
    """The official result as the latest-game lookup has read it."""
    if game["percentage"] is None and game["imps"] is None:
        return {"missing": both_ways.UNREAD}
    if game["general_rank"] is None:
        return {"missing": both_ways.UNPUBLISHED}
    return {
        "percentage": game["percentage"],
        "imps": game["imps"],
        "place": game["general_rank"],
        "pairs": game["general_team_count"],
    }


def _mark_latest_games(found: Dict[str, Any]) -> Dict[str, Any]:
    """The answer about the latest games; one without a report says why, next to FFBridge's official result."""
    stored_id = str(found["player_id"])
    for game in found["games"]:
        archived = _left_out(stored_id, str(game["session_id"]))
        if not archived and not _live_game_left_out(game, stored_id):
            continue
        game.update(both_ways.LISTED, player_seat=None, partner_seat=None)
        if archived and game["percentage"] is None and game["imps"] is None:
            result = _no_report_from_copy(f"lancelot:{stored_id}", stored_id, str(game["session_id"]))["official_result"]
            if result:
                game.update(
                    percentage=result["percentage"], imps=result["imps"],
                    general_rank=result["place"], general_team_count=result["pairs"],
                )
        game["summary"] = player_games.format_game_summary(game)
        if game is found["games"][0]:
            found["summary"] = game["summary"]
    return found


def personalize(
    df: pl.DataFrame,
    player_id: str,
    session_id: Optional[str] = None,
) -> Tuple[pl.DataFrame, Dict[str, Any]]:
    """Add the player-centric flag columns exactly as filter_dataframe does
    (the Pair_Direction branch: cached mldfs are reduced to the core column
    set before augmentation, so the lineup_* Lancelot columns are absent).

    ``player_id`` may be a license, Lancelot id, or Classic id. A player who sat
    in both directions gets NoReport.
    """
    pid = str(player_id)
    stored_id = stored_player_id(pid, session_id)
    if both_ways.leaves_out(_seats_of(df, stored_id)):
        raise both_ways.NoReport(_no_report(df, stored_id, session_id, pid))
    for player_direction, pair_direction, partner_direction, opponent_pair_direction in _SEAT_TUPLES:
        id_col = pl.col(f"Player_ID_{player_direction}").cast(pl.Utf8)
        rows = df.filter(id_col == stored_id)
        if rows.height == 0:
            continue
        partner_id = rows[f"Player_ID_{partner_direction}"][0]
        df = df.with_columns(
            id_col.eq(stored_id).alias("Boards_I_Played"),
        )
        df = df.with_columns(
            pl.col("Boards_I_Played").and_(pl.col("Declarer_Direction").eq(player_direction)).alias("Boards_I_Declared"),
            pl.col("Boards_I_Played").and_(pl.col("Declarer_Direction").eq(partner_direction)).alias("Boards_Partner_Declared"),
        )
        df = df.with_columns(
            pl.col("Boards_I_Played").alias("Boards_We_Played"),
            pl.col("Boards_I_Played").alias("Our_Boards"),
            (pl.col("Boards_I_Declared") | pl.col("Boards_Partner_Declared")).alias("Boards_We_Declared"),
        )
        df = df.with_columns(
            (pl.col("Boards_I_Played") & ~pl.col("Boards_We_Declared") & pl.col("Contract").ne("PASS")).alias("Boards_Opponent_Declared"),
        )
        meta = {
            "player_id": pid,
            "matched_player_id": stored_id,
            "player_name": rows[f"Player_Name_{player_direction}"][0] if f"Player_Name_{player_direction}" in rows.columns else None,
            "player_direction": player_direction,
            "partner_id": str(partner_id),
            "partner_name": rows[f"Player_Name_{partner_direction}"][0] if f"Player_Name_{partner_direction}" in rows.columns else None,
            "partner_direction": partner_direction,
            "pair_direction": pair_direction,
            "opponent_pair_direction": opponent_pair_direction,
            "game_date": str(df["Date"].first()) if "Date" in df.columns else None,
        }
        return df, meta
    raise PlayerNotInCopy(f"Player {pid} not found in any Player_ID_[NESW] column of the cached postmortem.")


def _holds_player(frame: pl.DataFrame, player_id: str) -> bool:
    return any((frame[f"Player_ID_{seat}"].cast(pl.Utf8) == player_id).any() for seat in "NESW")


def _require_final_archive_copy(frame: pl.DataFrame, session_id: Any, source: str) -> None:
    """Refuse an archived copy that is not FFBridge's final result.

    The archives keep final results only. A copy archived before that rule
    (every Pct_NS 0) reads as missing, so the rebuilt cache frame is used.
    """
    reason = create.unarchivable_reason(frame)
    if reason is not None:
        raise FileNotFoundError(
            f"{source} copy of session {session_id} is not final: {reason}. "
            f"Generate it again with ffbridge_postmortem_generate(session_id={str(session_id)!r})."
        )


def _own_cache_file(player_id: str, session_id: str) -> Optional[pathlib.Path]:
    """The cache file built for this player's session, or None."""
    path = create.cache_parquet_path(session_id, stored_player_id(player_id, session_id), CACHE_DIR)
    return path if path.is_file() else None


def _own_newer_file(player_id: str, session_id: str) -> Optional[pathlib.Path]:
    """The player's own cache file, when it was built after the archived copy.

    The archive refuses a newer build that holds one club of a game of many,
    so the player's newest results may be in his own file only.
    """
    stored = normalized.newest_copy(HIERARCHICAL_DIR, session_id)
    path = _own_cache_file(player_id, session_id) if stored is not None else None
    if path is None or path.stat().st_mtime <= datetime.fromisoformat(stored["archived_at"]).timestamp():
        return None
    return path if create.cached_frame_usable(path) else None


def data_version(player_id: str, session_id: str) -> str:
    """Differs whenever ``load_postmortem`` would read other data for this game."""
    own = _own_cache_file(player_id, session_id)
    stored = normalized.newest_copy(HIERARCHICAL_DIR, session_id)
    try:
        flat = archive.resolve_archived_session(session_id).name
    except FileNotFoundError:
        flat = None
    return json.dumps([stored and stored["revision"], flat, own and own.stat().st_mtime_ns])


def _rebuilt_cache_file(player_id: str, session_id: str) -> pathlib.Path:
    """The player's cache file for a session whose archived copies can't be used."""
    path = _own_cache_file(player_id, session_id)
    if path is not None:
        return path
    raise FileNotFoundError(
        f"Session {session_id} was archived before FFBridge published its percentages "
        f"and has no rebuilt postmortem for player {player_id}. Generate it again with "
        f"ffbridge_postmortem_generate(player_id={player_id!r}, session_id={session_id!r})."
    )


def _load_hierarchical_postmortem(
    player_id: str, session_id: str
) -> Tuple[pl.DataFrame, Dict[str, Any]]:
    if HIERARCHICAL_DIR is None:
        raise FileNotFoundError("Hierarchical postmortem archive is not configured")
    if not (HIERARCHICAL_DIR / "metadata.json").is_file():
        raise FileNotFoundError(
            f"Hierarchical postmortem archive is unavailable: {HIERARCHICAL_DIR}"
        )
    if not normalized.hierarchical_has_session(HIERARCHICAL_DIR, session_id):
        raise FileNotFoundError(
            f"Hierarchical archive has no session {session_id}"
        )
    metadata = json.loads(
        (HIERARCHICAL_DIR / "metadata.json").read_text(encoding="utf-8")
    )
    mapping = metadata.get("column_mapping")
    if not isinstance(mapping, dict) or not mapping:
        raise FileNotFoundError(
            f"Hierarchical archive metadata lacks column_mapping: {HIERARCHICAL_DIR}"
        )
    columns = [
        column
        for column in mapping
        if column not in {"session_id", "_result_row_id"}
    ]
    frame = normalized.normalized_player_report(
        HIERARCHICAL_DIR,
        session_id=str(session_id),
        player_ids=[stored_player_id(player_id, session_id)],
        columns=columns,
        only_player_rows=False,
    )
    if frame.is_empty():
        raise FileNotFoundError(
            f"Hierarchical archive has no rows for session {session_id}"
        )
    _require_final_archive_copy(frame, session_id, "Hierarchical archive")
    # An archive not yet migrated with migrate_ffbridge_deal_mismatch.py lacks the flag.
    frame = create.without_imp_percentages(deal_check.ensure_deal_mismatch(frame))
    frame, meta = personalize(frame, str(player_id), session_id)
    frame = archive.restore_pair_direction(frame, meta["pair_direction"])
    frame = attach_opening_lead(frame, str(session_id))
    meta.update(
        {
            "deal_mismatch_notice": deal_check.deal_mismatch_notice(frame),
            "imp_notice": imp_notice(frame),
            "session_id": str(session_id),
            "cache_file": None,
            "data_source": "hierarchical_archive",
            "archive_file": None,
            "requested_id": str(player_id),
            "cache_player_id": None,
            "hierarchical_dir": str(HIERARCHICAL_DIR),
        }
    )
    return frame, meta


def load_session_for_predictions(session_id: str) -> Tuple[pl.DataFrame, Dict[str, Any]]:
    """Every board in one archived session, with no player and nothing written."""
    sid = str(session_id).strip()
    if HIERARCHICAL_DIR is None:
        raise FileNotFoundError("Hierarchical postmortem archive is not configured")
    if not (HIERARCHICAL_DIR / "metadata.json").is_file():
        raise FileNotFoundError(
            f"Hierarchical postmortem archive is unavailable: {HIERARCHICAL_DIR}"
        )
    if not normalized.hierarchical_has_session(HIERARCHICAL_DIR, sid):
        raise FileNotFoundError(
            f"Session {sid} is not in the postmortem archive, so there are no boards to predict"
        )
    metadata = json.loads((HIERARCHICAL_DIR / "metadata.json").read_text(encoding="utf-8"))
    mapping = metadata.get("column_mapping")
    if not isinstance(mapping, dict) or not mapping:
        raise FileNotFoundError(
            f"Hierarchical archive metadata lacks column_mapping: {HIERARCHICAL_DIR}"
        )
    columns = [column for column in mapping if column not in {"session_id", "_result_row_id"}]
    frame = normalized.normalized_player_report(
        HIERARCHICAL_DIR,
        session_id=sid,
        player_ids=[],
        columns=columns,
        only_player_rows=False,
    )
    if frame.is_empty():
        raise FileNotFoundError(f"Hierarchical archive has no rows for session {sid}")
    _require_final_archive_copy(frame, sid, "Hierarchical archive")
    frame = create.without_imp_percentages(deal_check.ensure_deal_mismatch(frame))
    game_date = None
    if "Date" in frame.columns:
        raw_date = frame["Date"].drop_nulls()
        if raw_date.len():
            game_date = str(raw_date[0])[:10]
    return frame, {
        "player_id": None,
        "session_id": sid,
        "game_date": game_date,
        "cache_file": None,
        "data_source": "hierarchical_archive",
        "archive_file": None,
        "requested_id": None,
        "cache_player_id": None,
        "hierarchical_dir": str(HIERARCHICAL_DIR),
    }


def _id_token(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() == "null":
        return None
    if text.endswith(".0"):
        text = text[:-2]
    try:
        return str(int(float(text)))
    except ValueError:
        return text


def _lineup_seat_ids(lineup: Dict[str, Any], seat: str) -> Tuple[Optional[str], Optional[str]]:
    player = lineup.get(seat)
    if not isinstance(player, dict):
        return None, None
    return _id_token(player.get("id")), _id_token(player.get("migrationId"))


def _opening_leads_from_scores(session_id: str) -> Optional[pl.DataFrame]:
    """Opening card from the Lancelot scores JSON cached during postmortem create."""
    directory = CACHE_DIR / "scores"
    if not directory.is_dir():
        return None
    rows: List[Dict[str, Any]] = []
    for path in directory.glob(f"*_{session_id}.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(payload, list):
            continue
        for board in payload:
            if not isinstance(board, dict):
                continue
            lineup = board.get("lineup")
            if not isinstance(lineup, dict):
                continue
            seats = {
                "N": _lineup_seat_ids(lineup, "northPlayer"),
                "E": _lineup_seat_ids(lineup, "eastPlayer"),
                "S": _lineup_seat_ids(lineup, "southPlayer"),
                "W": _lineup_seat_ids(lineup, "westPlayer"),
            }
            lead = str(board.get("lead") or "").strip()
            board_number = board.get("boardNumber")
            variants = []
            for index in (0, 1):
                ids = {seat: pair[index] for seat, pair in seats.items()}
                if any(value is None for value in ids.values()):
                    continue
                variants.append(ids)
            for ids in variants:
                rows.append(
                    {
                        "Board": board_number,
                        "Player_ID_N": ids["N"],
                        "Player_ID_E": ids["E"],
                        "Player_ID_S": ids["S"],
                        "Player_ID_W": ids["W"],
                        "Lead": lead or None,
                    }
                )
    if not rows:
        return None
    return pl.DataFrame(rows).unique(
        subset=["Board", "Player_ID_N", "Player_ID_E", "Player_ID_S", "Player_ID_W"],
        keep="first",
    )


def attach_opening_lead(frame: pl.DataFrame, session_id: Optional[str]) -> pl.DataFrame:
    """Make Lead SQL-able. Prefer a stored column, else the cached score payload."""
    if (
        "Lead" in frame.columns
        and frame.get_column("Lead").drop_nulls().len() > 0
    ):
        return frame
    leads = _opening_leads_from_scores(str(session_id)) if session_id else None
    keyed = [
        column
        for column in ("Board", "Player_ID_N", "Player_ID_E", "Player_ID_S", "Player_ID_W")
        if column in frame.columns
    ]
    if leads is None or len(keyed) < 5:
        if "Lead" in frame.columns:
            return frame
        return frame.with_columns(pl.lit(None).cast(pl.Utf8).alias("Lead"))
    without_lead = frame.drop("Lead") if "Lead" in frame.columns else frame
    joined = without_lead.with_columns(
        [pl.col(column).cast(pl.Utf8) for column in keyed if column != "Board"]
        + [pl.col("Board").cast(pl.Int64, strict=False)]
    ).join(
        leads.with_columns(pl.col("Board").cast(pl.Int64, strict=False)),
        on=keyed,
        how="left",
    )
    return joined


# (manifest path, mtime) -> one row per (player_id, session_id, Date) in the
# hierarchical archive.
_player_sessions_cache: Dict[Tuple[str, float], pl.DataFrame] = {}
_player_sessions_lock = threading.Lock()

# The players of each archived copy, stored beside the archive: a SHA-256 checksum, then a
# Parquet table. A copy never changes, so only copies that are not in this file yet are
# read. The page and the service both use it, and it can be deleted at any time.
ARCHIVE_PLAYERS_FILENAME = "players.bin"
_ARCHIVE_PLAYERS_SCHEMA = {
    "session_id": pl.String,
    "revision": pl.String,
    "players": pl.List(pl.String),
    "both_directions": pl.List(pl.Boolean),  # for each of the players: sat North-South and East-West
}
_COPIES_READ_AT_ONCE = 500


def _read_copy_players(copies: pl.DataFrame) -> pl.DataFrame:
    """The players in the results files of these manifest rows (one copy per session).

    A copy whose file is missing or damaged is left out: it must not hide the games of everybody.
    """
    mapping = json.loads(
        (HIERARCHICAL_DIR / "metadata.json").read_text(encoding="utf-8")
    )["column_mapping"]
    seats = []
    for seat in "NESW":
        entry = mapping[f"Player_ID_{seat}"]
        column = pl.col(str(entry["storage_column"]))
        if entry.get("field"):
            column = column.struct.field(str(entry["field"]))
        seats.append(column.cast(pl.Utf8).alias(seat))

    def read(some: pl.DataFrame) -> pl.DataFrame:
        players = (
            pl.scan_parquet([str(HIERARCHICAL_DIR / path) for path in some["results_path"]])
            .select(pl.col("session_id").cast(pl.Utf8), *seats)
            .unpivot(index="session_id", variable_name="seat", value_name="player_id")
            .drop_nulls("player_id")
            .select("session_id", "player_id", pl.col("seat").is_in(["N", "S"]).alias("north_south"))
            .unique()
            .collect(engine="streaming")  # the in-memory engine takes up to 6 GB for the whole archive
            .group_by("session_id", "player_id")
            .agg((pl.len() == 2).alias("both_directions"))
            .sort("session_id", "player_id")
            .group_by("session_id", maintain_order=True)
            .agg(pl.col("player_id").alias("players"), "both_directions")
        )
        return some.join(players, on="session_id", how="left").select(
            "session_id", "revision", pl.col("players", "both_directions").fill_null([])
        )

    parts = [pl.DataFrame(schema=_ARCHIVE_PLAYERS_SCHEMA)]
    for some in copies.select("session_id", "revision", "results_path").iter_slices(_COPIES_READ_AT_ONCE):
        try:
            parts.append(read(some))
        except (OSError, pl.exceptions.PolarsError):
            for one in some.iter_slices(1):
                try:
                    parts.append(read(one))
                except (OSError, pl.exceptions.PolarsError) as exc:
                    print(f"[ffbridge-postmortem] archived game {one['session_id'][0]} can't be read: {exc!r}", flush=True)
    return pl.concat(parts)


def _stored_copy_players(path: pathlib.Path) -> pl.DataFrame:
    """The stored list; empty when there is none or the file is damaged."""
    try:
        content = path.read_bytes()
    except OSError as exc:
        why = repr(exc)
    else:
        digest, table = content[:32], content[32:]
        why = "damaged"
        if hashlib.sha256(table).digest() == digest:
            stored = pl.read_parquet(io.BytesIO(table))
            if dict(stored.schema) == _ARCHIVE_PLAYERS_SCHEMA:
                return stored
            why = "other columns"
    print(f"[ffbridge-postmortem] {path} is made from every archived game: {why}", flush=True)
    return pl.DataFrame(schema=_ARCHIVE_PLAYERS_SCHEMA)


def _store_copy_players(players: pl.DataFrame, path: pathlib.Path) -> None:
    table = io.BytesIO()
    players.write_parquet(table, compression="zstd")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        try:
            temporary.write_bytes(hashlib.sha256(table.getvalue()).digest() + table.getvalue())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)  # can fail as well, on a folder that can't be written
    except OSError as exc:  # the answer doesn't need the file
        print(f"[ffbridge-postmortem] {path} not written: {exc!r}", flush=True)


def _hierarchical_player_sessions() -> pl.DataFrame:
    """Every (player_id, session_id, Date) in the hierarchical archive, and whether the player sat in both directions."""
    manifest_path = HIERARCHICAL_DIR / "manifest.parquet"
    key = (str(manifest_path), manifest_path.stat().st_mtime)
    with _player_sessions_lock:
        cached = _player_sessions_cache.get(key)
        if cached is not None:
            return cached
        manifest = normalized.latest_hierarchical_manifest(HIERARCHICAL_DIR)
        copy = ["session_id", "revision"]
        path = HIERARCHICAL_DIR / ARCHIVE_PLAYERS_FILENAME
        known = _stored_copy_players(path).join(manifest, on=copy, how="semi")
        missing = manifest.join(known, on=copy, how="anti")
        if missing.height:
            known = pl.concat([known, _read_copy_players(missing)])
            _store_copy_players(known, path)
        frame = (
            known.join(manifest.select(*copy, "Date"), on=copy)
            .explode("players", "both_directions")
            .drop_nulls("players")
            .select(pl.col("players").alias("player_id"), "session_id", "Date", "both_directions")
        )
        _player_sessions_cache.clear()
        _player_sessions_cache[key] = frame
        return frame


def _archived_games(lancelot_id: str, both_directions: bool = False) -> set[str]:
    """Session ids of a player's games in the hierarchical archive; only those with both directions if asked."""
    if HIERARCHICAL_DIR is None or not (HIERARCHICAL_DIR / "metadata.json").is_file():
        return set()
    rows = _hierarchical_player_sessions().filter(pl.col("player_id") == lancelot_id)
    if both_directions:
        rows = rows.filter("both_directions")
    return set(rows["session_id"])


def _newest_hierarchical_session(player_id: str) -> Optional[Tuple[str, str]]:
    """(session_id, date) of the player's newest session in the hierarchical archive."""
    if HIERARCHICAL_DIR is None or not (HIERARCHICAL_DIR / "metadata.json").is_file():
        return None
    rows = _hierarchical_player_sessions().filter(
        pl.col("player_id") == stored_player_id(player_id)
    )
    if rows.is_empty():
        return None
    row = rows.sort(["Date", "session_id"]).row(-1, named=True)
    return row["session_id"], str(row["Date"])


def _newer_unarchived_game(player_id: str, archived_date: str) -> Optional[str]:
    """Session id of the latest cached postmortem that is not in the hierarchical
    archive and was played after ``archived_date``; None when there is none.

    Games played since the last archive run exist only as on-demand cache files.
    An archived copy without this player's club doesn't count.
    """
    archived = set(
        _hierarchical_player_sessions().filter(
            pl.col("player_id") == stored_player_id(player_id)
        )["session_id"]
    )
    newest: Optional[Tuple[str, str]] = None  # (date, session_id)
    for entry in list_cached_postmortems(player_id):
        if entry["session_id"] in archived:
            continue
        if entry.get("source") == "archive":
            path = archive.resolve_archive_dir() / entry["file"]
        else:
            path = CACHE_DIR / entry["file"]
        game_date = str(pl.read_parquet(path, columns=["Date"])["Date"].first())[:10]
        if game_date > archived_date and (newest is None or game_date > newest[0]):
            newest = (game_date, entry["session_id"])
    return newest[1] if newest is not None else None


def load_postmortem(player_id: str, session_id: Optional[str] = None) -> Tuple[pl.DataFrame, Dict[str, Any]]:
    """Load a player's postmortem (latest game when session_id is None) and
    personalize it for the player. Returns (df, meta).

    The hierarchical archive is preferred: older per-player cache files predate
    columns such as DD_Lead_Cost and SC_Guess_Declarer. An archived copy with
    every Pct_NS 0 was stored before FFBridge published the game; it is
    skipped, so the cache frame the generator rebuilt is read instead. The
    player's own file is also read when it is newer than the archived copy, or
    when that copy lacks the player's club. NoReport if the player sat in both
    directions, also for the latest game: never an older game instead.
    """
    requested_id = str(player_id)
    stored_id = stored_player_id(requested_id, session_id)
    player_id = f"lancelot:{stored_id}"
    if session_id is None:
        newest = _newest_hierarchical_session(player_id)
        if newest is not None:
            newer = _newer_unarchived_game(player_id, newest[1])
            session_id = newer if newer is not None else newest[0]
    own: Optional[pathlib.Path] = None
    if session_id is not None:
        refuse_both_directions(requested_id, str(session_id))
        own = _own_newer_file(player_id, str(session_id))
        if own is None:
            try:
                return _load_hierarchical_postmortem(requested_id, str(session_id))
            except FileNotFoundError:
                pass
            except PlayerNotInCopy:
                own = _own_cache_file(player_id, str(session_id))
                if own is None:
                    raise
    if own is not None:
        path, is_archive, cache_player_id = own, False, _parse_cache_filename(own.name)["player_id"]
    else:
        path, is_archive, cache_player_id = _resolve_postmortem_file(player_id, session_id)
    df = _read_parquet_cached(path)
    if is_archive and session_id is not None and not _holds_player(df, stored_id):
        own = _own_cache_file(player_id, str(session_id))
        if own is not None:
            path, is_archive = own, False
            cache_player_id = _parse_cache_filename(path.name)["player_id"]
            df = _read_parquet_cached(path)
    if is_archive and create.unarchivable_reason(df) is not None:
        if session_id is None:
            session_id = str(archive.archived_sessions_for_player([stored_id])["session_id"][0])
        path = _rebuilt_cache_file(player_id, str(session_id))
        is_archive, cache_player_id = False, _parse_cache_filename(path.name)["player_id"]
        df = _read_parquet_cached(path)
    if is_archive:
        resolved_session_id = str(session_id) if session_id is not None else str(
            archive.archived_sessions_for_player([stored_id])["session_id"][0]
        )
    else:
        parsed = _parse_cache_filename(path.name)
        if parsed is None:
            raise ValueError(f"Invalid postmortem cache filename: {path.name}")
        resolved_session_id = parsed["session_id"]
    df, meta = personalize(create.without_imp_percentages(df), player_id, resolved_session_id)
    meta["player_id"] = requested_id
    if is_archive:
        df = archive.restore_pair_direction(df, meta["pair_direction"])
    meta["session_id"] = resolved_session_id
    meta["cache_file"] = path.name
    meta["data_source"] = "archive" if is_archive else "cache"
    meta["archive_file"] = str(path) if is_archive else None
    meta["requested_id"] = requested_id
    meta["cache_player_id"] = cache_player_id
    meta["deal_mismatch_notice"] = deal_check.deal_mismatch_notice(df)
    meta["imp_notice"] = imp_notice(df)
    df = attach_opening_lead(df, resolved_session_id)
    return df, meta


def process_sql_macros(sql: str, meta: Dict[str, Any]) -> str:
    """Same substitutions as PostmortemBase.process_prompt_macros."""
    for macro, key in (
        ("{Player_Direction}", "player_direction"),
        ("{Partner_Direction}", "partner_direction"),
        ("{Pair_Direction}", "pair_direction"),
        ("{Opponent_Pair_Direction}", "opponent_pair_direction"),
    ):
        value = meta.get(key)
        if value is not None:
            sql = sql.replace(macro, str(value))
    return sql


def prepare_postmortem_sql(sql: str, meta: Dict[str, Any]) -> str:
    """Substitute player macros and accept DuckDB's FROM-first form."""
    prepared = process_sql_macros(sql.strip().rstrip(";"), meta)
    if not _READS_SELF.search(prepared):
        prepared = f"FROM {CON_REGISTER_NAME} " + prepared
    return prepared


def polars_result(result: Any) -> pl.DataFrame:
    """Read a DuckDB result. Older connections have Arrow but no ``.pl()``."""
    to_polars = getattr(result, "pl", None)
    if callable(to_polars):
        frame = to_polars()
        if isinstance(frame, pl.DataFrame):
            return frame
    for name in ("fetch_arrow_table", "to_arrow_table", "arrow"):
        method = getattr(result, name, None)
        if callable(method):
            return pl.from_arrow(method())
    fetchall = getattr(result, "fetchall", None)
    description = getattr(result, "description", None)
    if callable(fetchall) and description:
        rows = fetchall()
        columns = [item[0] for item in description]
        return pl.DataFrame(
            {name: [row[index] for row in rows] for index, name in enumerate(columns)}
        )
    raise AttributeError(f"{type(result).__name__} has no Polars or Arrow result")


def sql_result_payload(result: pl.DataFrame, sql: str, limit: int) -> Dict[str, Any]:
    """JSON rows for one query. row_count is the number of rows returned."""
    truncated = result.height > limit
    shown = result.head(limit)
    return {
        "sql": sql,
        "columns": list(shown.columns),
        "rows": shown.to_dicts(),
        "row_count": shown.height,
        "truncated": truncated,
    }


def run_sql(df: pl.DataFrame, sql: str, meta: Dict[str, Any], limit: Optional[int] = None) -> Dict[str, Any]:
    """Run DuckDB SQL against the postmortem dataframe registered as 'self'."""
    import ffbridge_session_predictions as session_predictions

    limit = max(1, min(limit or DEFAULT_SQL_ROW_LIMIT, MAX_SQL_ROW_LIMIT))
    sql = prepare_postmortem_sql(sql, meta)
    prediction_info = None
    if session_predictions.sql_needs_predictions(sql):
        df, prediction_info = session_predictions.cached_session_predictions(
            df, meta.get("session_id"), CACHE_DIR
        )
    # One SELECT that reads only this dataframe, with the statistics apps' limits on time, memory and rows.
    result = run_duckdb_sql(sql, lambda con: con.register(CON_REGISTER_NAME, df), limit=limit)
    payload = sql_result_payload(result, sql, limit)
    if prediction_info and prediction_info.get("warning"):
        payload["warning"] = prediction_info["warning"]
    if meta.get("deal_mismatch_notice"):
        payload["deal_warning"] = meta["deal_mismatch_notice"]
    if meta.get("imp_notice"):
        payload["score_warning"] = meta["imp_notice"]
    return payload


def score_source(
    df: pl.DataFrame, meta: Dict[str, Any], board: Optional[int] = None, language: str = "en"
) -> Dict[str, Any]:
    """Where the pair's score came from, as the app's report section says it (mlBridgeScoreSourceReport)."""
    from mlBridge.mlBridgeScoreSourceReport import session_payload

    return {"meta": meta, **session_payload(df, meta["pair_direction"], "Boards_I_Played", language, board)}


def board_results(
    df: pl.DataFrame,
    meta: Dict[str, Any],
    only_my_boards: bool = True,
    columns: Optional[List[str]] = None,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    """Per-board rows, defaulting to the boards the player actually played."""
    limit = max(1, min(limit or DEFAULT_SQL_ROW_LIMIT, MAX_SQL_ROW_LIMIT))
    if only_my_boards and "Boards_I_Played" in df.columns:
        df = df.filter(pl.col("Boards_I_Played"))
    wanted = columns or BOARD_SUMMARY_COLUMNS
    missing = [c for c in wanted if c not in df.columns]
    selected = [c for c in wanted if c in df.columns]
    if not selected:
        raise ValueError(f"None of the requested columns exist. Missing: {missing}")
    if "Board" in df.columns:
        df = df.sort("Board")
    df = df.select(selected).head(limit)
    return {
        "meta": meta,
        "columns": selected,
        "missing_columns": missing,
        "rows": df.to_dicts(),
        "row_count": df.height,
    }


def prediction_report(
    player_id: str,
    session_id: Optional[str],
    view: str,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    """Board-by-board predictions or pair rankings for one session."""
    import ffbridge_session_predictions as session_predictions

    if view not in ("boards", "rankings"):
        raise ValueError("view must be boards or rankings")
    limit = max(1, min(limit or DEFAULT_SQL_ROW_LIMIT, MAX_SQL_ROW_LIMIT))
    df, meta = load_postmortem(player_id, session_id)
    payload = session_predictions.prediction_payload(
        df,
        meta.get("session_id"),
        CACHE_DIR,
        view=view,
        limit=limit,
    )
    payload["meta"] = meta
    return payload


def prediction_by_session(
    *,
    session_id: Optional[str] = None,
    club: Optional[str] = None,
    on_date: Optional[str] = None,
    view: str,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    """Club prediction boards or rankings for a session, or for a club and date.

    No player is required and no postmortem is saved. Of a game of many clubs both
    list the club asked for; without one, the boards list every club and the
    rankings the club with the most pairs.
    """
    import ffbridge_session_predictions as session_predictions

    if view not in ("boards", "rankings"):
        raise ValueError("view must be boards or rankings")
    limit = max(1, min(limit or DEFAULT_SQL_ROW_LIMIT, MAX_SQL_ROW_LIMIT))
    requested_club = str(club).strip() if club is not None and str(club).strip() else None
    available = None
    if session_id is not None and str(session_id).strip():
        sid = str(session_id).strip()
        if not sid.isdigit():
            raise ValueError("session_id must contain only digits")
        found: Dict[str, Any] = {"session_id": sid}
    elif requested_club:
        available = None
        if not on_date and HIERARCHICAL_DIR is not None and (HIERARCHICAL_DIR / "metadata.json").is_file():
            manifest = normalized.latest_hierarchical_manifest(HIERARCHICAL_DIR)
            if not manifest.is_empty():
                available = set(manifest["session_id"].cast(pl.Utf8).to_list())
        found = session_predictions.resolve_club_session(requested_club, on_date, available=available)
        sid = str(found["session_id"])
    else:
        raise ValueError("session_id or club is required")
    if available is not None and requested_club and requested_club.isdigit():
        # The Elo results and the archive can file a session under different clubs (a shared tournament id,
        # seen live 2026-12-03): skip archived sessions of another club, newest first, at most 20.
        wanted_club = requested_club.lstrip("0") or "0"
        for _ in range(20):
            frame, meta = load_session_for_predictions(sid)
            archived_clubs = session_predictions.archive_club_codes(frame, sid)
            if not archived_clubs or wanted_club in archived_clubs:
                break
            available.discard(sid)
            found = session_predictions.resolve_club_session(requested_club, on_date, available=available)
            sid = str(found["session_id"])
        else:
            raise FileNotFoundError(f"No archived session of club {requested_club} among its latest 20")
    try:
        frame, meta = load_session_for_predictions(sid)
    except FileNotFoundError as exc:
        if "not in the postmortem archive" not in str(exc):
            raise
        where = f" (club {found.get('club_code')}, {found.get('date')})" if found.get("date") else ""
        raise FileNotFoundError(
            f"Session {sid}{where} has no postmortem yet: call ffbridge_postmortem_generate for a player "
            "who played it, then call again."
        ) from exc
    archived_clubs = session_predictions.archive_club_codes(frame, sid)
    wanted = None
    if requested_club and requested_club.isdigit():
        wanted = requested_club.lstrip("0") or "0"
    elif requested_club:
        wanted = found.get("club_code")
    if wanted and archived_clubs and wanted not in archived_clubs:
        raise FileNotFoundError(
            f"Session {sid} archive is club {', '.join(archived_clubs)}, not {wanted}"
        )
    if found.get("date"):
        meta["game_date"] = found["date"]
    meta["club_code"] = found.get("club_code") or (wanted if wanted in archived_clubs else next(iter(archived_clubs), None))
    if found.get("tournament_name"):
        meta["tournament_name"] = found["tournament_name"]
    if found.get("latest_with_postmortem"):
        meta["latest_with_postmortem"] = True
        meta["newer_sessions_without_postmortem"] = found["newer_sessions_without_postmortem"]
    payload = session_predictions.prediction_payload(
        frame,
        sid,
        CACHE_DIR,
        view=view,
        limit=limit,
        club=wanted,
    )
    if payload.get("club_code"):
        meta["club_code"] = payload["club_code"]
    payload["meta"] = meta
    payload["session_id"] = sid
    return payload


def hierarchical_board_results(
    player_id: str,
    session_id: str,
    *,
    only_my_boards: bool = True,
    columns: Optional[List[str]] = None,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    """Produce a report from projected hierarchical board/result leaves."""
    if HIERARCHICAL_DIR is None:
        raise FileNotFoundError("Hierarchical postmortem archive is not configured")
    if not (HIERARCHICAL_DIR / "metadata.json").is_file():
        raise FileNotFoundError(
            f"Hierarchical postmortem archive is unavailable: {HIERARCHICAL_DIR}"
        )
    if not normalized.hierarchical_has_session(HIERARCHICAL_DIR, session_id):
        raise FileNotFoundError(
            f"Hierarchical archive has no session {session_id}"
        )
    refuse_both_directions(player_id, str(session_id))
    wanted = columns or BOARD_SUMMARY_COLUMNS
    context_columns = [
        *[f"Player_ID_{seat}" for seat in "NESW"],
        *[f"Player_Name_{seat}" for seat in "NESW"],
        "Declarer_Direction",
        "Contract",
        "Date",
        "Pct_NS",
        "Pct_EW",
    ]
    selected = list(dict.fromkeys([*wanted, *context_columns]))
    frame = normalized.normalized_player_report(
        HIERARCHICAL_DIR,
        session_id=str(session_id),
        player_ids=[stored_player_id(player_id, session_id)],
        columns=selected,
        only_player_rows=only_my_boards,
    )
    frame, meta = personalize(create.without_imp_percentages(frame), str(player_id), session_id)
    frame = archive.restore_pair_direction(frame, meta["pair_direction"])
    frame = attach_opening_lead(frame, str(session_id))
    meta.update(
        {
            "imp_notice": imp_notice(frame),
            "session_id": str(session_id),
            "data_source": "hierarchical_archive",
            "requested_id": str(player_id),
            "hierarchical_dir": str(HIERARCHICAL_DIR),
        }
    )
    return board_results(
        frame,
        meta,
        only_my_boards=only_my_boards,
        columns=wanted,
        limit=limit,
    )


def schema_columns(df: pl.DataFrame, pattern: Optional[str] = None, limit: Optional[int] = None) -> Dict[str, Any]:
    """Column names (with dtypes) of the augmented postmortem dataframe,
    optionally filtered by a case-insensitive regex. The frame has thousands
    of columns, hence the cap."""
    limit = max(1, min(limit or MAX_SCHEMA_COLUMNS, MAX_SCHEMA_COLUMNS))
    names = sorted(df.columns)
    if pattern:
        rx = re.compile(pattern, re.IGNORECASE)
        names = [c for c in names if rx.search(c)]
    truncated = len(names) > limit
    names = names[:limit]
    dtypes = dict(zip(df.columns, (str(t) for t in df.dtypes)))
    return {
        "total_columns": df.width,
        "matched_columns": len(names),
        "truncated": truncated,
        "columns": {c: dtypes[c] for c in names},
    }


def archive_rows(
    *,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    series_id: Optional[str] = None,
    session_id: Optional[str] = None,
    player_id: Optional[str] = None,
    columns: Optional[List[str]] = None,
    limit: int = DEFAULT_SQL_ROW_LIMIT,
) -> Dict[str, Any]:
    """Read bounded historical rows with filters pushed into Parquet scans."""
    limit = max(1, min(limit, MAX_SQL_ROW_LIMIT))
    files = archive.dataset_files()
    if not files:
        raise FileNotFoundError(
            "The FFBridge postmortem analytics dataset has not been compacted"
        )
    requested = columns or BOARD_SUMMARY_COLUMNS
    mandatory = ["Date", "session_id", "Pct_NS", "Pct_EW"]
    if player_id is not None:
        mandatory.extend(f"Player_ID_{seat}" for seat in "NESW")
    wanted = list(dict.fromkeys([*requested, *mandatory]))
    lazy_frames: list[pl.LazyFrame] = []
    for path in files:
        schema = pl.scan_parquet(path).collect_schema()
        available = [column for column in wanted if column in schema]
        lazy_frames.append(pl.scan_parquet(path).select(available))
    recent = pathlib.Path(r"e:/bridge/data/ffbridge/recent/ffbridge_boards_recent.parquet")
    if recent.is_file():
        schema = pl.scan_parquet(recent).collect_schema()
        available = [column for column in wanted if column in schema]
        recent_lf = pl.scan_parquet(recent).select(available)
        if "session_id" in schema.names() and "session_id" in wanted:
            id_frames = [
                frame.select(pl.col("session_id").cast(pl.String))
                for frame in lazy_frames
                if "session_id" in frame.collect_schema().names()
            ]
            if id_frames:
                known = pl.concat(id_frames, how="vertical_relaxed")
                recent_lf = recent_lf.with_columns(
                    pl.col("session_id").cast(pl.String)
                ).join(known, on="session_id", how="anti", maintain_order="left")
        lazy_frames.append(recent_lf)
    query = pl.concat(lazy_frames, how="diagonal_relaxed")
    if date_from is not None:
        query = query.filter(pl.col("Date").cast(pl.Date) >= date.fromisoformat(date_from))
    if date_to is not None:
        query = query.filter(pl.col("Date").cast(pl.Date) <= date.fromisoformat(date_to))
    if series_id is not None:
        if "series_id" not in query.collect_schema():
            raise ValueError("Archive dataset does not contain series_id")
        query = query.filter(pl.col("series_id").cast(pl.String) == str(series_id))
    if session_id is not None:
        query = query.filter(pl.col("session_id").cast(pl.String) == str(session_id))
    if player_id is not None:
        stored_id = stored_player_id(player_id, session_id)
        query = query.filter(
            pl.any_horizontal(
                *(
                    pl.col(f"Player_ID_{seat}").cast(pl.String) == stored_id
                    for seat in "NESW"
                )
            )
        )
    result = query.limit(limit + 1).collect(engine="streaming")
    truncated = result.height > limit
    result = create.without_imp_percentages(result.head(limit)).select(
        column for column in requested if column in result.columns
    )
    return {
        "columns": result.columns,
        "rows": result.to_dicts(),
        "row_count": result.height,
        "truncated": truncated,
        "filters": {
            "date_from": date_from,
            "date_to": date_to,
            "series_id": series_id,
            "session_id": session_id,
            "player_id": player_id,
        },
    }


def list_source_sessions(
    player_id: str,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
) -> Dict[str, Any]:
    listed = create.list_source_sessions(
        player_id,
        date_from=date_from,
        date_to=date_to,
        cache_dir=CACHE_DIR,
    )
    return {**listed, "sessions": mark_left_out(listed["sessions"], f"lancelot:{listed['player_id']}")}


def last_game(
    player: str,
    clubs: Optional[List[str]] = None,
) -> Dict[str, Any]:
    result = _mark_latest_games(player_games.last_game(player, clubs))
    game = result.get("game")
    if game:
        entry = {
            "session_id": str(game["session_id"]),
            "date": game.get("date"),
            "raw_date": game.get("date"),
            "club": game.get("club_name"),
            "organization_id": game.get("club_code"),
            "organization_name": game.get("club_name"),
            "group_id": game.get("group_id"),
            "competition_label": game.get("competition"),
            "session_label": game.get("competition"),
            "description": " ".join(
                str(value)
                for value in (
                    game.get("date"),
                    game.get("competition"),
                    game.get("club_name"),
                )
                if value
            ),
            "series_id": game.get("series_id"),
            "team_id": game.get("team_id"),
            "results_url": game.get("results_url"),
            "listing_source": "live Lancelot latest-game lookup",
        }
        with _live_session_entries_lock:
            _live_session_entries[(str(result["player_id"]), entry["session_id"])] = entry
    return result


def played_today(
    player: str,
    clubs: Optional[List[str]] = None,
) -> Dict[str, Any]:
    return _mark_latest_games(player_games.played_today(player, clubs))


def generate_postmortems(
    player_id: str,
    session_id: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    force: bool = False,
    continue_on_error: Optional[bool] = None,
) -> Dict[str, Any]:
    live_entry = None
    if session_id is not None and str(session_id).lower() != "latest":
        sid = str(session_id)
        stored_id = stored_player_id(player_id, sid)
        archived = sid in _archived_games(stored_id)
        if not force and (_left_out(stored_id, sid) if archived else sid in _live_left_out(stored_id)):
            # There is no report to build for this player.
            row = {"session_id": sid, "player_id": stored_id, "status": "cached", "cache_file": None, **both_ways.LISTED}
            return {
                "player_id": stored_id,
                "requested_id": str(player_id),
                "status": "cached",
                "session_id": sid,
                "cache_file": None,
                "sessions": [row],
                "count": 1,
            }
        key = (stored_id, sid)
        with _live_session_entries_lock:
            live_entry = _live_session_entries.get(key)
        if live_entry is None:
            indexed = create.list_source_sessions(
                f"lancelot:{stored_id}",
                cache_dir=CACHE_DIR,
            )
            if not any(str(row["session_id"]) == sid for row in indexed["sessions"]):
                last_game(f"lancelot:{stored_id}")
                with _live_session_entries_lock:
                    live_entry = _live_session_entries.get(key)
    return _mark_generated(
        create.generate_postmortems(
            player_id,
            session_id=session_id,
            date_from=date_from,
            date_to=date_to,
            force=force,
            continue_on_error=continue_on_error,
            cache_dir=CACHE_DIR,
            session_entry=live_entry,
        )
    )


def _mark_generated(answer: Dict[str, Any]) -> Dict[str, Any]:
    """The games are ``sessions`` when a job starts and ``results`` in its status."""
    return {
        **answer,
        **{
            key: mark_left_out(answer[key], f"lancelot:{answer['player_id']}")
            for key in ("sessions", "results")
            if answer.get(key)
        },
    }


def generate_status(job_id: str) -> Dict[str, Any]:
    return _mark_generated(create.generate_status(job_id))
