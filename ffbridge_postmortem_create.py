"""Streamlit-free FFBridge postmortem creation (Lancelot + augment + cache).

Streamlit (ffbridge_streamlit.py) and the MCP server both call this module so
they write the same ``cache/df-{session_id}-{player_id}.parquet`` files. The
Lancelot fetch / convert / column-reduce / AllAugmentations path is the one
the Streamlit app uses; this file just drops ``st.session_state``.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
import threading
import time
import unicodedata
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import requests
from dotenv import load_dotenv
from tqdm import tqdm

_APP_DIR = pathlib.Path(__file__).resolve().parent
_REQUIRED_LIBS = ("mlBridge",)


def _is_lib_dir(p: pathlib.Path) -> bool:
    return p.is_dir() and (p / "__init__.py").is_file()


def _ensure_mlbridge_on_path() -> None:
    candidates = (
        _APP_DIR / "mlBridge",
        _APP_DIR.parent / "mlBridge",
        _APP_DIR.parent.parent / "mlBridge",
    )
    found = next((p for p in candidates if _is_lib_dir(p)), None)
    if found is None:
        raise FileNotFoundError(
            "mlBridge not found at " + " or ".join(str(p) for p in candidates)
        )
    for root in (_APP_DIR, found.parent, found):
        s = str(root)
        if s not in sys.path:
            sys.path.append(s)


_ensure_mlbridge_on_path()

import polars as pl

import ffbridge_bridgeinter_postmortem as bridgeinter
import ffbridge_bridgeplus_postmortem as bridgeplus
import ffbridge_deal_check as deal_check
import ffbridge_postmortem_archive as postmortem_archive
import ffbridge_postmortem_normalized as postmortem_normalized
import mlBridge.mlBridgeFFLib as mlBridgeFFLib
import mlBridge.mlBridgeFFIndexLib as mlBridgeFFIndexLib
from mlBridge.mlBridgeAugmentLib import AllAugmentations, AllHandRecordAugmentations

DEFAULT_CACHE_DIR = pathlib.Path(
    os.environ.get("FFBRIDGE_POSTMORTEM_CACHE_DIR", str(_APP_DIR / "cache"))
)
DEFAULT_HIERARCHICAL_DIR = postmortem_normalized.resolve_hierarchical_dir(
    DEFAULT_CACHE_DIR
)
DEFAULT_SD_PRODUCTIONS = 40
# On-demand games get the same lead and SuitC columns as the pipeline archive,
# so the lead / SuitC favorites work on a game played today.
LEAD_SUITC_COLUMNS = ("DD_Lead_Cost", "SD_Lead_Cost", "SC_Guess_Declarer")
SD_LEAD_SAMPLES = 20  # the archive's sample count, so its cached positions are reused
SD_LEAD_DIR = pathlib.Path(
    os.environ.get("FFBRIDGE_SD_LEAD_DIR", r"E:\bridge\data\ffbridge\ffbridge_sd_lead_cache")
)
_lead_caches: Optional[Dict[str, Any]] = None
_lead_caches_lock = threading.Lock()
# SDLeadCache and SuitCCache are not thread-safe; on-demand augmentations that
# use them run one at a time.
_lead_augment_lock = threading.Lock()


def on_demand_lead_caches() -> Dict[str, Any]:
    """{"sd_lead": SDLeadCache, "suitc": SuitCCache} shared by this process.

    SD_LEAD_DIR (FFBRIDGE_SD_LEAD_DIR) and the SuitC cache (SUITC_CACHE_DIR)
    must exist: they hold the archive's solved positions and holdings.
    """
    global _lead_caches
    with _lead_caches_lock:
        if _lead_caches is None:
            from mlBridge import mlBridgeSuitCLib
            from mlBridge.mlBridgeAugmentLib import SDLeadCache

            suitc = mlBridgeSuitCLib.SuitCCache()
            for name, directory in (("SD lead", SD_LEAD_DIR), ("SuitC", suitc.directory)):
                if not directory.is_dir():
                    raise FileNotFoundError(f"{name} cache directory not found: {directory}")
            _lead_caches = {
                "sd_lead": SDLeadCache(SD_LEAD_SAMPLES, "contract", SD_LEAD_DIR),
                "suitc": suitc,
            }
        return _lead_caches
FFBRIDGE_RESULTS_ORIGIN = "https://www.ffbridge.fr"


def _public_id(value: Any) -> str:
    text = str(value).strip() if value is not None else ""
    if not text or text.lower() == "none":
        return ""
    return text


def ffbridge_results_page_url(
    *,
    session_id: Any,
    group_id: Any = None,
    team_id: Any = None,
) -> Optional[str]:
    """Public FFBridge results page for a session, optionally a pair."""
    sid = _public_id(session_id)
    gid = _public_id(group_id)
    if not sid or not gid:
        return None
    tid = _public_id(team_id)
    if tid:
        return (
            f"{FFBRIDGE_RESULTS_ORIGIN}/competitions/results/groups/{gid}"
            f"/sessions/{sid}/pairs/{tid}"
        )
    return (
        f"{FFBRIDGE_RESULTS_ORIGIN}/competitions/results/groups/{gid}"
        f"/sessions/{sid}/ranking"
    )


def resolve_session_group_id(
    session_id: Any,
    *,
    organization_id: Any = None,
    cache_dir: pathlib.Path | None = None,
    token: Optional[str] = None,
) -> Optional[str]:
    """Return the public results group id for a Lancelot session.

    ``competitions/sessions/{id}`` lists each club's group. When
    ``organization_id`` is provided it must match that club; a single-group
    session is used as-is. A session Lancelot does not have (HTTP 404)
    returns None.
    """
    sid = _public_id(session_id)
    if not sid:
        return None
    directory = pathlib.Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
    try:
        data = _fetch_lancelot_json_cached(
            f"competitions/sessions/{sid}",
            f"sessions/{sid}",
            token,
            directory,
        )
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else None
        if status == 404:
            _log(f"Lancelot session {sid} was not found; no results group id")
            return None
        raise
    if not isinstance(data, dict):
        return None
    wanted = _public_id(organization_id)
    matches: list[tuple[str, set[str]]] = []
    for group_session in data.get("groupSessions") or []:
        group = group_session.get("group") or {}
        group_id = _public_id(group.get("id"))
        if not group_id:
            continue
        organization = (
            ((group.get("phase") or {}).get("stade") or {}).get("organization")
            or {}
        )
        codes = {
            _public_id(organization.get("ffbCode")),
            _public_id(organization.get("id")),
            _public_id(organization.get("migrationId")),
        }
        codes.discard("")
        matches.append((group_id, codes))
    if wanted:
        for group_id, codes in matches:
            if wanted in codes:
                return group_id
    if len(matches) == 1:
        return matches[0][0]
    return None

# Same column set _finalize_mldf_for_report keeps before AllAugmentations.
CORE_MLDF_COLUMNS = [
    "Date",
    "Section_Name",
    "Board",
    "PBN",
    "Pair_Direction",
    "Dealer",
    "Vul",
    "Declarer",
    "Contract",
    "Result",
    "Lead",
    "Score_EW",
    "Score_NS",
    "Pct_NS",
    "Pct_EW",
    "MP_NS",
    "MP_EW",
    "MP_Top",
    "Pair_Number_NS",
    "Pair_Number_EW",
    "Player_ID_N",
    "Player_ID_E",
    "Player_ID_S",
    "Player_ID_W",
    "Player_Name_N",
    "Player_Name_E",
    "Player_Name_S",
    "Player_Name_W",
]

PCT_COLUMNS = ("MP_NS", "MP_EW", "MP_Top", "Pct_NS", "Pct_EW")
# Present only on a frame whose percentages did not come from FFBridge.
PCT_SOURCE_COLUMN = bridgeplus.PCT_SOURCE_COLUMN
PCT_SOURCE_BRIDGEPLUS = bridgeplus.PCT_SOURCE

TeamProgress = Callable[[Sequence[Any]], Iterable[Any]]


def _log(msg: str) -> None:
    print(f"[ffbridge-postmortem-create] {msg}", flush=True)


def _elapsed_if_slow(label: str, started: float, threshold_s: float = 30.0) -> None:
    elapsed = time.time() - started
    if elapsed > threshold_s:
        _log(f"{label} elapsed {elapsed:.1f}s")


def cache_parquet_path(
    session_id: Any,
    player_id: str,
    cache_dir: Optional[pathlib.Path] = None,
) -> pathlib.Path:
    directory = pathlib.Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
    return directory / f"df-{session_id}-{player_id}.parquet"


def _archive_context(
    meta: "LancelotSessionMeta",
    game_entry: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "series_id": (
            game_entry.get("series_id")
            or game_entry.get("migration_series_id")
            or game_entry.get("competition_id")
        ),
        "group_id": meta.group_id,
        "organization_id": meta.org_id,
        "organization_name": meta.organization_name,
        "source_updated_at": (
            game_entry.get("updatedAt")
            or game_entry.get("updated_at")
            or game_entry.get("date")
        ),
    }


def _entry_archive_context(game_entry: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "series_id": (
            game_entry.get("series_id")
            or game_entry.get("migration_series_id")
            or game_entry.get("competition_id")
        ),
        "group_id": game_entry.get("group_id"),
        "organization_id": game_entry.get("organization_id"),
        "organization_name": (
            game_entry.get("organization_name") or game_entry.get("club")
        ),
        "source_updated_at": (
            game_entry.get("updatedAt")
            or game_entry.get("updated_at")
            or game_entry.get("date")
        ),
    }


def _write_hierarchical_if_configured(
    frame: pl.DataFrame,
    session_id: str,
    archive_result: Dict[str, Any],
    *,
    series_id: Any,
) -> Optional[Dict[str, Any]]:
    output_dir = postmortem_normalized.resolve_hierarchical_dir(DEFAULT_CACHE_DIR)
    if output_dir is None or not (output_dir / "metadata.json").is_file():
        return None
    return postmortem_normalized.write_hierarchical_session(
        frame,
        session_id=str(session_id),
        revision=str(archive_result["revision"]),
        output_dir=output_dir,
        series_id=str(series_id) if series_id is not None else None,
    )


def unarchivable_reason(frame: pl.DataFrame) -> Optional[str]:
    """Why a postmortem frame must stay out of the archives, or None.

    The archives keep FFBridge's final results. A game FFBridge has not scored
    yet (every Pct_NS 0) or scored only provisionally by its organizer is
    archived later, once it is rebuilt with published percentages.
    """
    if PCT_SOURCE_COLUMN in frame.columns:
        return f"its percentages are provisional ({frame[PCT_SOURCE_COLUMN][0]})"
    if "Pct_NS" in frame.columns and frame["Pct_NS"].cast(pl.Float64, strict=False).fill_null(0.0).eq(0.0).all():
        return "FFBridge has not published its percentages"
    return None


# Columns made from the field in which FFBridge sends percentages, or IMPs.
FFBRIDGE_SCORE_COLUMNS = (
    "Pct_NS", "Pct_EW", "MP_NS", "MP_EW", "Declarer_Pct",
    "DD_Pct_Max_Diff_NS", "DD_Pct_Max_Diff_EW", "EV_Pct_Max_Diff_NS", "EV_Pct_Max_Diff_EW",
)


def without_imp_percentages(frame: pl.DataFrame) -> pl.DataFrame:
    """``frame`` with empty percentages for every session scored in IMPs.

    FFBridge's label for the scoring is wrong or missing for some sessions. The
    scores show it: North-South and East-West add up to 1 in percentages and to
    about 0 in IMPs. Boards with 0 for both are not published yet, or average.
    """
    present = [column for column in FFBRIDGE_SCORE_COLUMNS if column in frame.columns]
    if not {"Pct_NS", "Pct_EW"} <= set(present):
        return frame
    ns, ew = (pl.col(column).cast(pl.Float64) for column in ("Pct_NS", "Pct_EW"))
    total = pl.when((ns != 0) | (ew != 0)).then(ns + ew).mean()
    if "session_id" in frame.columns:
        total = total.over("session_id")
    in_imps = frame.select((total < 0.5).fill_null(False).alias("in_imps"))["in_imps"]
    if not in_imps.any():
        return frame
    return frame.with_columns(pl.when(~in_imps).then(pl.col(column)).alias(column) for column in present)


def _better_archived_copy(
    frame: pl.DataFrame, session_id: Any, built_at: Optional[float]
) -> Optional[str]:
    """Why the session's archived copy must stay the newest one, or None.

    A game of many clubs is built for one player, from his club's tables only.
    Saved as the newest copy, it would hide every other club's results.
    """
    hierarchical_dir = postmortem_normalized.resolve_hierarchical_dir(DEFAULT_CACHE_DIR)
    stored = postmortem_normalized.newest_copy(hierarchical_dir, session_id)
    if stored is not None:
        lineups = postmortem_normalized.archived_lineups(hierarchical_dir, stored)
    else:
        rows = postmortem_archive.latest_manifest().filter(pl.col("session_id") == str(session_id))
        if rows.is_empty():
            return None
        stored = rows.row(0, named=True)
        lineups = pl.read_parquet(
            postmortem_archive.resolve_archived_session(session_id),
            columns=list(postmortem_archive.LINEUP_COLUMNS),
        )
    if built_at is not None and built_at <= datetime.fromisoformat(stored["archived_at"]).timestamp():
        return "the archived copy is newer than this build"
    less = postmortem_archive.holds_less(frame, lineups)
    return f"the archived copy holds more ({less})" if less else None


def _archive_frame(
    frame: pl.DataFrame,
    session_id: Any,
    *,
    context: Mapping[str, Any],
    series_id: Any,
    built_at: Optional[float] = None,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """Archive a finished postmortem (flat and hierarchical), unless it is not final
    or the archive already has a better copy. ``built_at`` is the time of the cache
    file that ``frame`` was read from; None for a frame built just now."""
    reason = unarchivable_reason(frame) or _better_archived_copy(frame, session_id, built_at)
    if reason is not None:
        _log(f"not archiving session {session_id}: {reason}")
        return {"archive_file": None, "revision": None}, None
    archive_result = postmortem_archive.archive_session(frame, session_id, context=context)
    hierarchical_result = _write_hierarchical_if_configured(
        frame, str(session_id), archive_result, series_id=series_id
    )
    return archive_result, hierarchical_result


def json_normalize_api(json_data: Any, separator: str = "_") -> pl.DataFrame:
    """Flatten Lancelot ranking/score payloads the way Streamlit did via pandas.

    Scan every row. The default infer_schema_length (100) treats a later
    player-image filename as a type clash when the first rows are null.
    """
    return pl.json_normalize(json_data, separator=separator, infer_schema_length=None)


def _as_int_str(value: Any) -> Optional[str]:
    return None if value is None else str(int(value))


def _ranking_player_id_matches(value: Any, player_id: int) -> bool:
    if value is None:
        return False
    try:
        return int(value) == player_id
    except (TypeError, ValueError):
        return False


def _ranking_player_id_expr(frame: pl.DataFrame, player_id: int) -> pl.Expr:
    matches = [
        pl.col(column).cast(pl.Int64, strict=False).eq(player_id)
        for column in ("team_player1_id", "team_player2_id")
        if column in frame.columns
    ]
    if not matches:
        return pl.lit(False)
    expr = matches[0]
    for extra in matches[1:]:
        expr = expr | extra
    return expr


def _ranking_display_name(team_d: Dict[str, Any], prefix: str) -> str:
    first = team_d.get(f"{prefix}_firstName")
    last = team_d.get(f"{prefix}_lastName")
    if first is not None or last is not None:
        return " ".join(part for part in (first, last) if part)
    raw = team_d.get(prefix)
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return ""


def _norm_digits(value: Any) -> str:
    return str(value or "").strip().lstrip("0") or "0"


# ---------------------------------------------------------------------------
# Auth + player resolution
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LancelotAuth:
    token: str
    lancelot_id: str
    license_number: str
    classic_person_id: Optional[str] = None


class PlayerNumberError(ValueError):
    """The number names no player, or two."""


@dataclass(frozen=True)
class ResolvedPlayer:
    lancelot_id: str
    license_number: Optional[str]
    requested_id: str
    classic_person_id: Optional[str] = None

    @property
    def reference(self) -> str:
        """This player as an argument: the bare id can be another player's license."""
        return f"lancelot:{self.lancelot_id}"

    def aliases(self) -> List[str]:
        out = {self.lancelot_id, self.requested_id}
        if self.license_number:
            out.add(self.license_number)
        if self.classic_person_id:
            out.add(self.classic_person_id)
        return sorted(out)


_auth_lock = threading.Lock()
_auth: Optional[LancelotAuth] = None
_resolve_cache: Dict[str, ResolvedPlayer] = {}


def _firebase_refresh_token() -> str:
    load_dotenv()
    email = os.getenv("FFBRIDGE_EMAIL")
    password = os.getenv("FFBRIDGE_PASSWORD")
    if not email or not password:
        raise ValueError(
            "No Lancelot bearer token and no FFBRIDGE_EMAIL/FFBRIDGE_PASSWORD "
            "in .env; cannot authenticate."
        )
    token = mlBridgeFFLib.firebase_sign_in(email, password)
    try:
        from dotenv import set_key

        set_key(str(_APP_DIR / ".env"), "FFBRIDGE_BEARER_TOKEN_LANCELOT", token)
    except Exception as e:
        _log(f"could not persist refreshed token to .env: {e}")
    return token


def ensure_lancelot_auth(*, force: bool = False) -> LancelotAuth:
    """Return a validated Lancelot session for the .env credentials."""
    global _auth
    with _auth_lock:
        if _auth is not None and not force:
            return _auth
        load_dotenv()
        token = os.getenv("FFBRIDGE_BEARER_TOKEN_LANCELOT")
        persons_me = None
        if token:
            try:
                persons_me = mlBridgeFFLib.get_persons_me(token)
            except Exception as e:
                _log(f"env Lancelot token rejected ({e}); refreshing via Firebase")
                token = None
        if persons_me is None:
            token = _firebase_refresh_token()
            persons_me = mlBridgeFFLib.get_persons_me(token)
        if not isinstance(persons_me, dict) or persons_me.get("id") is None:
            raise ValueError(
                "Lancelot persons/me did not return a person record"
            )
        auth = LancelotAuth(
            token=token,
            lancelot_id=str(persons_me["id"]),
            license_number=str(persons_me.get("ffbId") or ""),
            classic_person_id=(
                str(persons_me["migrationId"]) if persons_me.get("migrationId") is not None else None
            ),
        )
        _auth = auth
        _log(
            f"authenticated lancelot_id={auth.lancelot_id} "
            f"license={auth.license_number}"
        )
        return auth


def _signed_in(call: Callable[[str], Any], token: Optional[str] = None) -> Any:
    """``call(token)``; when FFBridge no longer accepts the token, once more with a new sign-in."""
    token = token or ensure_lancelot_auth().token
    try:
        return call(token)
    except requests.HTTPError as error:
        if error.response is None or error.response.status_code != 401:
            raise
    current = ensure_lancelot_auth()
    if current.token == token:
        current = ensure_lancelot_auth(force=True)
    return call(current.token)


def _id_text(value: Any) -> str:
    text = str(value or "").strip()
    if text.endswith(".0"):
        text = text[:-2]
    if text.isdigit():
        return text.lstrip("0") or "0"
    return text


def _index_session_player_ids(session_id: str) -> set[str]:
    try:
        index_dir = _find_player_session_index_dir()
    except FileNotFoundError:
        return set()
    path = index_dir / mlBridgeFFIndexLib.SESSIONS_FILENAME
    if not path.is_file():
        return set()
    frame = (
        pl.scan_parquet(path)
        .filter(pl.col("session_id").cast(pl.Utf8) == str(session_id))
        .select("lancelot_person_id")
        .collect()
    )
    return {
        token
        for value in frame["lancelot_person_id"].to_list()
        if (token := _id_text(value))
    }


def _session_player_ids(session_id: str) -> set[str]:
    """Lancelot ids of players in one session, from the index and the Elo build."""
    found = _index_session_player_ids(session_id)
    import ffbridge_session_predictions as session_predictions

    found.update(session_predictions.session_lancelot_ids(session_id))
    return found


def _person_who_played(
    persons: pl.DataFrame,
    player_id: str,
    session_id: str,
) -> Optional[Dict[str, Any]]:
    """The one ambiguous candidate who played ``session_id``, or None."""
    matches = mlBridgeFFIndexLib.lookup_person_matches(persons, player_id)
    played = _session_player_ids(session_id)
    if not played:
        return None
    chosen = [
        row
        for row in matches.to_dicts()
        if _id_text(row.get("lancelot_person_id")) in played
    ]
    if len(chosen) == 1:
        return chosen[0]
    if len(chosen) > 1:
        names = ", ".join(
            f"lancelot:{row.get('lancelot_person_id')} = {row.get('display_name')}"
            for row in chosen
        )
        raise PlayerNumberError(
            f"Player identifier {player_id!r} matches {len(chosen)} players in "
            f"session {session_id}: {names}."
        )
    return None


def _resolved_from_person(person: Dict[str, Any], requested_id: str) -> ResolvedPlayer:
    return ResolvedPlayer(
        lancelot_id=str(person["lancelot_person_id"]),
        license_number=(
            str(person["license_number"])
            if person.get("license_number") is not None
            else None
        ),
        requested_id=str(requested_id),
        classic_person_id=(
            str(person["classic_person_id"])
            if person.get("classic_person_id") is not None
            else None
        ),
    )


def resolve_player(
    player_id: str,
    *,
    token: Optional[str] = None,
    session_id: Optional[str] = None,
) -> ResolvedPlayer:
    """Map a Lancelot, Classic/migration, or license id to one player.

    ``9500754`` (license) and ``246273`` (Lancelot id) resolve to the same
    person when they belong to the same Lancelot record. Explicit ``license:``,
    ``classic:``, and ``lancelot:`` prefixes disambiguate numeric collisions.
    A bare collision with ``session_id`` uses the player who played that session.
    """
    requested = str(player_id).strip()
    if not requested:
        raise ValueError("player_id is required")
    prefix, _, number = requested.rpartition(":")
    kind = prefix.strip().lower() or None

    try:
        indexed = _resolve_player_from_index(requested, session_id=session_id)
    except FileNotFoundError:
        indexed = None
    if indexed is not None:
        return indexed

    cached = _resolve_cache.get(requested)
    if cached is not None:
        return cached

    auth = None
    if token is None:
        auth = ensure_lancelot_auth()
        token = auth.token
    else:
        try:
            auth = ensure_lancelot_auth()
        except Exception:
            auth = None

    if auth is not None:
        if (kind in (None, "lancelot") and number == auth.lancelot_id) or (
            kind in (None, "license") and _norm_digits(number) == _norm_digits(auth.license_number)
        ):
            resolved = ResolvedPlayer(
                lancelot_id=auth.lancelot_id,
                license_number=auth.license_number or None,
                requested_id=requested,
                classic_person_id=auth.classic_person_id,
            )
            _resolve_cache[requested] = resolved
            return resolved

    if number.isdigit() and kind in (None, "license"):
        items = _signed_in(lambda current: mlBridgeFFLib.search_persons(number, current), token)
        if len(items) == 1:
            item = items[0]
            license_number = str(item.get("ffbId") or "")
            if license_number and _norm_digits(license_number) == _norm_digits(number):
                resolved = ResolvedPlayer(
                    lancelot_id=str(item["id"]),
                    license_number=license_number,
                    requested_id=requested,
                    classic_person_id=(
                        str(item["migrationId"]) if item.get("migrationId") is not None else None
                    ),
                )
                _resolve_cache[requested] = resolved
                return resolved

    if kind not in (None, "lancelot"):
        raise PlayerNumberError(f"No FFBridge player found for {requested}.")
    resolved = ResolvedPlayer(lancelot_id=number, license_number=None, requested_id=requested)
    _resolve_cache[requested] = resolved
    return resolved


# ---------------------------------------------------------------------------
# Source session list
# ---------------------------------------------------------------------------


def _parse_session_date(value: Any) -> Optional[str]:
    if not value:
        return None
    return str(value)[:10]


def _session_recency_key(entry: Mapping[str, Any]) -> tuple[str, int]:
    date_text = _parse_session_date(
        entry.get("date") or entry.get("session_date") or entry.get("raw_date")
    ) or ""
    sid = str(entry.get("session_id") or "")
    try:
        sid_n = int(sid)
    except ValueError:
        sid_n = 0
    return (date_text, sid_n)


def sessions_newest_first(
    sessions: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Newest session date first; session_id breaks ties."""
    return sorted((dict(row) for row in sessions), key=_session_recency_key, reverse=True)


def _in_date_window(date_str: Optional[str], date_from: Optional[str], date_to: Optional[str]) -> bool:
    if date_from is None and date_to is None:
        return True
    if not date_str:
        return False
    if date_from and date_str < date_from:
        return False
    if date_to and date_str > date_to:
        return False
    return True


def fetch_logged_in_source_sessions(token: str) -> List[Dict[str, Any]]:
    """All playable Lancelot sessions for the authenticated user (newest first)."""
    items: List[Dict[str, Any]] = []
    page = 1
    while True:
        response = mlBridgeFFLib.lancelot_get(
            f"results/search/me?currentPage={page}", token=token
        )
        if not isinstance(response, dict):
            raise ValueError(
                "Lancelot results/search/me returned "
                f"{type(response).__name__}, not an object"
            )
        items.extend(response.get("items") or [])
        pagination = response.get("pagination") or {}
        if not pagination.get("has_next_page") or page >= 20:
            break
        page += 1

    sessions: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for item in items:
        session = item.get("session") or {}
        session_id = session.get("id")
        if session_id is None or not session.get("hasResult"):
            continue
        sid = str(session_id)
        if sid in seen:
            continue
        seen.add(sid)
        group = item.get("group") or {}
        stade = (group.get("phase") or {}).get("stade") or {}
        organization = stade.get("organization") or {}
        competition = (stade.get("competitionDivision") or {}).get("label") or ""
        date_str = _parse_session_date(item.get("date"))
        session_label = session.get("label") or group.get("label") or competition
        organization_name = organization.get("name") or organization.get("label") or ""
        description = " ".join(part for part in [date_str, session_label, organization_name] if part)
        sessions.append(
            {
                "session_id": sid,
                "date": date_str,
                "club": organization_name,
                "organization_id": organization.get("ffbCode"),
                "organization_name": organization_name,
                "group_id": group.get("id"),
                "competition_label": competition or session_label,
                "session_label": session_label,
                "description": description,
                "raw_date": item.get("date"),
            }
        )
    return sessions_newest_first(sessions)


def _find_player_session_index_dir() -> pathlib.Path:
    configured = os.environ.get("FFBRIDGE_PLAYER_SESSION_INDEX_DIR", "").strip()
    if configured:
        directory = pathlib.Path(configured)
        required = mlBridgeFFIndexLib.index_paths(directory)
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                "FFBRIDGE_PLAYER_SESSION_INDEX_DIR is incomplete; missing: "
                + ", ".join(missing)
            )
        return directory

    candidates = [
        mlBridgeFFIndexLib.default_index_dir(),
        _APP_DIR.parent.parent
        / "Elo_Ratings"
        / "data"
        / "ffbridge"
        / "player_session_index",
    ]
    for directory in candidates:
        if all(path.is_file() for path in mlBridgeFFIndexLib.index_paths(directory)):
            return directory
    raise FileNotFoundError(
        "No shared Lancelot player-session index found. Set "
        "FFBRIDGE_PLAYER_SESSION_INDEX_DIR or build the index under "
        "/data/ffbridge/player_session_index."
    )


def _resolve_player_from_index(
    player_id: str,
    session_id: Optional[str] = None,
) -> Optional[ResolvedPlayer]:
    index_dir = _find_player_session_index_dir()
    persons = mlBridgeFFIndexLib.load_persons(index_dir)
    try:
        person = mlBridgeFFIndexLib.lookup_person(persons, player_id)
    except ValueError as error:
        person = None
        if session_id and ":" not in str(player_id):
            person = _person_who_played(persons, player_id, session_id)
        if person is None:
            raise PlayerNumberError(str(error)) from error
    if person is None:
        return None
    return _resolved_from_person(person, player_id)


def resolve_player_from_index_query(
    player: str,
) -> Optional[Tuple[ResolvedPlayer, Optional[str]]]:
    """Resolve a name or number from the local persons index. None if missing."""
    query = str(player or "").strip()
    if not query:
        raise ValueError("player is required; provide a player name or number")
    try:
        persons = mlBridgeFFIndexLib.load_persons(_find_player_session_index_dir())
    except FileNotFoundError:
        return None
    if query.isdigit() or ":" in query:
        person = mlBridgeFFIndexLib.lookup_person(persons, query)
        if person is None:
            return None
        resolved = ResolvedPlayer(
            lancelot_id=str(person["lancelot_person_id"]),
            license_number=(
                str(person["license_number"])
                if person.get("license_number") is not None
                else None
            ),
            requested_id=query,
            classic_person_id=(
                str(person["classic_person_id"])
                if person.get("classic_person_id") is not None
                else None
            ),
        )
        return resolved, person.get("display_name")
    matches = mlBridgeFFIndexLib.lookup_persons_by_name(persons, query, limit=10)
    if not matches:
        return None
    if len(matches) != 1:
        summaries = [
            {
                "name": row.get("display_name"),
                "player_id": row.get("lancelot_person_id"),
                "license_number": row.get("license_number"),
            }
            for row in matches
        ]
        raise ValueError(
            f"Player name {query!r} matched {len(matches)} people; "
            f"provide a license number. Candidates: {summaries}"
        )
    person = matches[0]
    resolved = ResolvedPlayer(
        lancelot_id=str(person["lancelot_person_id"]),
        license_number=(
            str(person["license_number"])
            if person.get("license_number") is not None
            else None
        ),
        requested_id=query,
        classic_person_id=(
            str(person["classic_person_id"])
            if person.get("classic_person_id") is not None
            else None
        ),
    )
    return resolved, person.get("display_name")


def fetch_other_player_source_sessions(
    lancelot_person_id: str,
    *,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Sessions for another player from the shared public-ranking index."""
    index_dir = _find_player_session_index_dir()
    rows = mlBridgeFFIndexLib.query_index_sessions(
        lancelot_person_id,
        date_from=date_from,
        date_to=date_to,
        index_dir=index_dir,
    ).to_dicts()

    sessions: List[Dict[str, Any]] = []
    for row in rows:
        sid = str(row["session_id"])
        date_str = _parse_session_date(row.get("session_date"))
        label = str(row.get("session_label") or "")
        club = str(row.get("club_name") or "")
        sessions.append(
            {
                "session_id": sid,
                "date": date_str,
                "club": club,
                "organization_id": row.get("club_id"),
                "organization_name": club,
                "group_id": None,
                "competition_label": label,
                "session_label": label,
                "description": " ".join(part for part in (date_str, label, club) if part),
                "raw_date": row.get("raw_date"),
                "series_id": row.get("series_id"),
                "team_id": row.get("team_id"),
                "listing_source": "shared Lancelot player-session index",
            }
        )
    return sessions_newest_first(sessions)


LIVE_SINCE_INDEX_TTL_S = 600.0
LIVE_SINCE_INDEX_CLUB_DAYS = 90
_live_since_index_cache: Dict[str, Tuple[float, List[Dict[str, Any]], List[str]]] = {}


def live_sessions_since_index(
    resolved: ResolvedPlayer,
    index_sessions: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """(games FFBridge published after the player-session index was built, what could not be read).

    The index is rebuilt only with the Elo data, so a player's newer games are
    missing from it. This runs the latest-game scan (configured simultaneous
    series plus the clubs the player played at in the last 90 days) from the
    index's newest game to today and keeps every game found that isn't in the
    index, shaped like an index entry. Cached per player for 10 minutes.
    """
    if not resolved.license_number:
        return [], []
    key = resolved.lancelot_id
    now = time.monotonic()
    hit = _live_since_index_cache.get(key)
    if hit is not None and hit[0] > now:
        return hit[1:]

    import ffbridge_player_game_service as player_games  # imports this module

    since = (datetime.now().date() - timedelta(days=LIVE_SINCE_INDEX_CLUB_DAYS)).isoformat()
    clubs = sorted({
        str(row["organization_id"])
        for row in index_sessions
        if str(row.get("organization_id") or "").isdigit() and str(row.get("date") or "") >= since
    })
    result = player_games._lookup(
        resolved.license_number,
        target_date=None,
        clubs=clubs or None,
        first_only=False,
        resolved=resolved,
        display_name=None,
        skip_unknown_clubs=True,
        listed={str(row["session_id"]) for row in index_sessions},
    )
    unread = [f"games of club {row['club_name'] or row['club_code']}" for row in result["club_errors"]]
    listed = {str(game["session_id"]) for game in result["games"]}
    unread += [f"game of {row['date']}" for row in result["game_errors"] if str(row["session_id"]) not in listed]
    rows = []
    for game in result["games"]:
        day = str(game.get("date") or "")[:10]
        label = str(game.get("competition") or "")
        club = str(game.get("club_name") or "")
        rows.append(
            {
                "session_id": str(game["session_id"]),
                "date": day,
                "club": club,
                "organization_id": game.get("club_code"),
                "organization_name": club,
                "group_id": game.get("group_id"),
                "competition_label": label,
                "session_label": label,
                "description": " ".join(part for part in (day, label, club) if part),
                "series_id": game.get("series_id"),
                "team_id": game.get("team_id"),
                "results_url": game.get("results_url"),
                "listing_source": "live Lancelot lookup since the player-session index",
            }
        )
    _live_since_index_cache[key] = (now + LIVE_SINCE_INDEX_TTL_S, rows, unread)
    return rows, unread


_person_name_cache: Dict[str, Tuple[str, str]] = {}


def _person_name_parts(license_number: str) -> Tuple[str, str]:
    """(last name, first name) for a license, for organizer pages that list players by name only."""
    key = _norm_digits(license_number)
    if key not in _person_name_cache:
        items = _signed_in(lambda token: mlBridgeFFLib.search_persons(key, token))
        match = next((item for item in items if _norm_digits(item.get("ffbId")) == key), None)
        if match is None:
            raise ValueError(f"No FFBridge person with license {license_number}")
        _person_name_cache[key] = (str(match.get("lastName") or ""), str(match.get("firstName") or ""))
    return _person_name_cache[key]


def list_source_sessions(
    player_id: str,
    *,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    token: Optional[str] = None,
    cache_dir: Optional[pathlib.Path] = None,
) -> Dict[str, Any]:
    """Playable Lancelot sessions for a player, with already_cached flags.

    The shared player-session index is enough to list games. Lancelot auth is
    needed when the index is missing and the requested player is the signed-in
    user (live ``results/search/me``), and for the additions below: games
    FFBridge published after the index was built, and organizer (Bridge+,
    BridgeInterNet) games it has not published yet. An addition that fails,
    sign-in included, is logged and the indexed games are still listed.
    "incomplete" is there only when newer games could not be read in full, and says which.
    """
    resolved = resolve_player(player_id, token=token)
    directory = pathlib.Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
    unread: List[str] = []
    try:
        source_sessions = fetch_other_player_source_sessions(
            resolved.lancelot_id,
            date_from=date_from,
            date_to=date_to,
        )
    except FileNotFoundError:
        auth = ensure_lancelot_auth()
        token = token or auth.token
        if resolved.lancelot_id != auth.lancelot_id:
            raise
        source_sessions = _signed_in(fetch_logged_in_source_sessions, token)
    else:
        # The index is only as new as its last build; add what FFBridge has published since.
        try:
            live, unread = live_sessions_since_index(resolved, source_sessions)
        except Exception as exc:  # additive: never hide the indexed games
            _log(f"Live lookup of games since the player-session index failed: {exc!r}")
            live, unread = [], ["newest games"]
        known = {row["session_id"] for row in source_sessions}
        source_sessions = [*source_sessions, *(row for row in live if row["session_id"] not in known)]
    sessions = []
    for entry in source_sessions:
        if not _in_date_window(entry.get("date"), date_from, date_to):
            continue
        cache_file = cache_parquet_path(entry["session_id"], resolved.lancelot_id, directory)
        row = dict(entry)
        row.pop("raw_date", None)
        usable = cached_frame_usable(cache_file)
        row["already_cached"] = usable
        row["cache_file"] = cache_file.name if usable else None
        sessions.append(row)
    sessions = sessions_newest_first(sessions)
    club_codes = [
        str(row.get("organization_id") or "")
        for row in sessions
        if str(row.get("organization_id") or "").isdigit()
    ]
    if club_codes and resolved.license_number:
        try:
            gaps = bridgeplus.gap_session_entries(
                player_id=resolved.lancelot_id,
                license_number=resolved.license_number,
                sessions=sessions,
                date_from=date_from,
                date_to=date_to,
                cache_dir=directory,
            )
        except (requests.RequestException, ValueError, OSError) as exc:
            _log(f"Bridge+ organizer check failed: {exc}")
            gaps = []
        known = {row["session_id"] for row in sessions}
        sessions.extend(row for row in gaps if row["session_id"] not in known)
        sessions = sessions_newest_first(sessions)
    if sessions and resolved.license_number:
        try:
            last_name, first_name = _person_name_parts(resolved.license_number)
            gaps = bridgeinter.gap_session_entries(
                player_id=resolved.lancelot_id,
                license_number=resolved.license_number,
                last_name=last_name,
                first_name=first_name,
                sessions=sessions,
                date_from=date_from,
                date_to=date_to,
            )
        except Exception as exc:  # additive: never hide the indexed games
            _log(f"BridgeInterNet organizer check failed: {exc!r}")
            gaps = []
        known = {row["session_id"] for row in sessions}
        sessions.extend(row for row in gaps if row["session_id"] not in known)
        sessions = sessions_newest_first(sessions)
    return {
        "player_id": resolved.lancelot_id,
        "player_license_number": resolved.license_number,
        "requested_id": resolved.requested_id,
        "sessions": sessions,
        "count": len(sessions),
        **({"incomplete": f"FFBridge's {' and '.join(unread)} could not be read just now. A newer game may be missing."} if unread else {}),
    }


def _normalized_person_name(value: Any) -> str:
    text = unicodedata.normalize("NFKD", str(value or ""))
    return " ".join(
        "".join(character for character in text if not unicodedata.combining(character))
        .casefold()
        .split()
    )


def _person_display_name(person: Dict[str, Any]) -> str:
    return " ".join(
        part
        for part in (
            str(person.get("firstName") or "").strip(),
            str(person.get("lastName") or "").strip(),
        )
        if part
    )


def resolve_player_query(
    player: str,
    *,
    auth: Optional[LancelotAuth] = None,
) -> Tuple[ResolvedPlayer, Optional[str]]:
    """Resolve a required player name or number."""
    current = auth or ensure_lancelot_auth()
    query = str(player).strip()
    if not query:
        raise ValueError("player is required; provide a player name or number")
    if query.isdigit() or ":" in query:
        return resolve_player(query, token=current.token), None

    people = _signed_in(lambda token: mlBridgeFFLib.search_persons(query, token), current.token)
    wanted = _normalized_person_name(query)
    exact = [
        person
        for person in people
        if wanted
        in {
            _normalized_person_name(_person_display_name(person)),
            _normalized_person_name(
                f"{person.get('lastName') or ''} {person.get('firstName') or ''}"
            ),
        }
    ]
    candidates = exact or people
    if len(candidates) != 1:
        summaries = [
            {
                "name": _person_display_name(person),
                "license_number": person.get("ffbId"),
            }
            for person in candidates[:10]
        ]
        raise ValueError(
            f"Player name {query!r} matched {len(candidates)} people; "
            f"provide a license number. Candidates: {summaries}"
        )
    person = candidates[0]
    if person.get("id") is None or person.get("ffbId") is None:
        raise ValueError(f"Lancelot returned an incomplete person record for {query!r}")
    resolved = ResolvedPlayer(
        lancelot_id=str(person["id"]),
        license_number=str(person["ffbId"]),
        requested_id=query,
        classic_person_id=(
            str(person["migrationId"]) if person.get("migrationId") is not None else None
        ),
    )
    return resolved, _person_display_name(person) or None


# ---------------------------------------------------------------------------
# Lancelot session -> mldf (same steps as Streamlit get_lancelot_session_mldf)
# ---------------------------------------------------------------------------


@dataclass
class LancelotSessionMeta:
    player_id: str
    session_id: str
    partner_id: Optional[str]
    player_license_number: Optional[str]
    partner_license_number: Optional[str]
    player_name: str
    partner_name: str
    group_id: Any
    org_id: Any
    tournament_date: Optional[str]
    organization_name: Any
    game_description: Any
    team_id: Any
    pair_direction: str
    opponent_pair_direction: str
    player_direction: str
    partner_direction: str
    section_name: Any
    team_number: Any
    game_url: str
    route_url: None = None


@dataclass
class LancelotSessionBuild:
    df: pl.DataFrame
    meta: LancelotSessionMeta
    ranking_df: pl.DataFrame
    scores_df: pl.DataFrame


def _fetch_lancelot_json_cached(
    path: str,
    cache_relpath: str,
    token: Optional[str],
    cache_dir: pathlib.Path,
    *,
    use_auth: bool = False,
    unpublished: Optional[Callable[[Any], bool]] = None,
) -> Any:
    """Lancelot JSON, cached on disk.

    ``unpublished(data)`` is true for a response FFBridge has not finished
    (scores or ranks still 0%). Such a response is never cached, and one
    cached before this check existed is downloaded again.
    """
    file_path = cache_dir.joinpath(cache_relpath).with_suffix(".json")
    if file_path.exists():
        cached = json.loads(file_path.read_text(encoding="utf-8"))
        if unpublished is None or not unpublished(cached):
            _log(f"loading Lancelot JSON cache {file_path}")
            return cached
        _log(f"Lancelot JSON cache {file_path} predates published results; downloading again")
    data = mlBridgeFFLib.lancelot_get(path, token=token if use_auth else None)
    if unpublished is not None and unpublished(data):
        _log(f"not caching {file_path}: FFBridge has not published results yet")
        file_path.unlink(missing_ok=True)
        return data
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def _note_is_zero(value: Any) -> bool:
    try:
        return float(value or 0) == 0.0
    except (TypeError, ValueError):
        return False


def scores_unpublished(scores_json: Any) -> bool:
    """A team's board scores whose percentages are all still 0 (FFBridge has not scored them)."""
    rows = scores_json if isinstance(scores_json, list) else (scores_json or {}).get("items") or []
    played = [row for row in rows if isinstance(row, dict) and str(row.get("contract") or "").strip()]
    return bool(played) and all(
        _note_is_zero(row.get("nsNote")) and _note_is_zero(row.get("ewNote")) for row in played
    )


def ranking_unpublished(ranking_json: Any) -> bool:
    """A session ranking with every pair still at 0% (published placeholders)."""
    rows = ranking_json if isinstance(ranking_json, list) else (ranking_json or {}).get("items") or []
    rows = [row for row in rows if isinstance(row, dict)]
    return bool(rows) and all(_note_is_zero(row.get("sessionScore")) for row in rows)


def cached_frame_usable(path: pathlib.Path) -> bool:
    """A cached postmortem parquet that exists and was built after FFBridge published percentages.

    A game built before publication has Pct_NS 0 on every board; it is rebuilt
    instead of reused. So is one built before opening leads were scored: the
    layout-4 archive requires DD_Lead_Cost.
    """
    if not path.is_file():
        return False
    schema = pl.read_parquet_schema(path)
    missing = [c for c in LEAD_SUITC_COLUMNS if c not in schema]
    if missing:
        _log(f"{path.name} lacks {missing} (built before lead / SuitC scoring); rebuilding")
        return False
    if PCT_SOURCE_COLUMN in schema:
        _log(f"{path.name} has provisional organizer percentages; rebuilding")
        return False
    try:
        pct = pl.read_parquet(path, columns=["Pct_NS"])["Pct_NS"]
    except (pl.exceptions.ColumnNotFoundError, pl.exceptions.SchemaError):
        return True
    if pct.fill_null(0.0).cast(pl.Float64, strict=False).fill_null(0.0).eq(0.0).all():
        _log(f"{path.name} was built before FFBridge published percentages; rebuilding")
        return False
    return True


def read_cached_frame(path: pathlib.Path) -> pl.DataFrame:
    """A cached postmortem frame with Deal_Mismatch.

    A frame cached before the deal check gets the column computed and is
    saved again, so augmentation is not repeated for a cheap derived flag. The
    file keeps its time: that is when its results were read from FFBridge.
    """
    frame = pl.read_parquet(path)
    if deal_check.DEAL_MISMATCH_COLUMN in frame.columns:
        return frame
    frame = deal_check.add_deal_mismatch(frame)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        frame.write_parquet(temporary)
        built = path.stat()
        os.utime(temporary, ns=(built.st_atime_ns, built.st_mtime_ns))
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    _log(f"{path.name}: added {deal_check.DEAL_MISMATCH_COLUMN}")
    return frame


def lancelot_session_meta(
    player_id: str,
    session_id: Any,
    game_entry: Dict[str, Any],
    *,
    token: Optional[str] = None,
    cache_dir: Optional[pathlib.Path] = None,
) -> Tuple[LancelotSessionMeta, pl.DataFrame, Dict[str, Any]]:
    """Ranking-only session metadata (no score download, no augment)."""
    directory = pathlib.Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
    directory.mkdir(parents=True, exist_ok=True)
    sid = int(session_id)
    resolved = resolve_player(str(player_id), token=token)
    pid = int(resolved.lancelot_id)
    ranking_json = _fetch_lancelot_json_cached(
        f"results/sessions/{sid}/ranking",
        f"rankings/{sid}",
        token,
        directory,
        unpublished=ranking_unpublished,
    )
    teams_df = json_normalize_api(ranking_json)
    match_df = teams_df.filter(_ranking_player_id_expr(teams_df, pid))
    if match_df.height == 0:
        raise ValueError(f"Player {resolved.lancelot_id} not found in ranking of session {sid}.")
    team_d = match_df.to_dicts()[0]
    is_player1 = _ranking_player_id_matches(team_d.get("team_player1_id"), pid)
    if not is_player1 and not _ranking_player_id_matches(
        team_d.get("team_player2_id"), pid
    ):
        raise ValueError(f"Player {resolved.lancelot_id} not found in ranking of session {sid}.")
    pair_direction = team_d["orientation"]
    me, partner = ("team_player1", "team_player2") if is_player1 else ("team_player2", "team_player1")
    team_id = team_d["team_id"]
    group_id = _public_id(game_entry.get("group_id")) or resolve_session_group_id(
        sid,
        organization_id=game_entry.get("organization_id"),
        cache_dir=directory,
        token=token,
    )
    meta = LancelotSessionMeta(
        player_id=_as_int_str(team_d.get(f"{me}_id")) or resolved.lancelot_id,
        session_id=str(sid),
        partner_id=_as_int_str(team_d.get(f"{partner}_id")),
        player_license_number=_as_int_str(team_d.get(f"{me}_ffbId")),
        partner_license_number=_as_int_str(team_d.get(f"{partner}_ffbId")),
        player_name=_ranking_display_name(team_d, me),
        partner_name=_ranking_display_name(team_d, partner),
        group_id=group_id,
        org_id=game_entry.get("organization_id"),
        tournament_date=_parse_session_date(game_entry.get("date") or game_entry.get("raw_date")),
        organization_name=game_entry.get("organization_name") or game_entry.get("club"),
        game_description=game_entry.get("competition_label"),
        team_id=team_id,
        pair_direction=pair_direction,
        opponent_pair_direction="EW" if pair_direction == "NS" else "NS",
        player_direction=pair_direction[0 if is_player1 else 1],
        partner_direction=pair_direction[1 if is_player1 else 0],
        section_name=team_d.get("section"),
        team_number=team_d.get("tableNumber"),
        game_url=ffbridge_results_page_url(
            session_id=sid,
            group_id=group_id,
            team_id=team_id,
        )
        or "",
    )
    return meta, teams_df, team_d


def build_lancelot_session_mldf(
    player_id: str,
    session_id: Any,
    game_entry: Dict[str, Any],
    *,
    token: Optional[str] = None,
    cache_dir: Optional[pathlib.Path] = None,
    team_progress: Optional[TeamProgress] = None,
) -> LancelotSessionBuild:
    """Download ranking + club scores and convert to the report mldf."""
    directory = pathlib.Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
    directory.mkdir(parents=True, exist_ok=True)
    sid = int(session_id)
    meta, teams_df, team_d = lancelot_session_meta(
        player_id, sid, game_entry, token=token, cache_dir=directory
    )
    _log(f"ranking teams_df shape: {teams_df.shape}")
    pair_direction = meta.pair_direction
    team_id = meta.team_id
    group_id = meta.group_id
    tournament_date = meta.tournament_date

    club_code = team_d.get("simultaneousId")
    if club_code is not None and "simultaneousId" in teams_df.columns:
        club_teams_df = teams_df.filter(pl.col("simultaneousId").eq(club_code))
    else:
        club_teams_df = teams_df
    team_ids = club_teams_df["team_id"].to_list()
    _log(f"Teams to fetch scores for: {len(team_ids)} (club_code={club_code})")

    t_scores = time.time()
    iterable: Iterable[Any] = team_ids
    if team_progress is not None:
        iterable = team_progress(team_ids)
    else:
        iterable = tqdm(team_ids, desc="Downloading team scores...")

    teams_jsons: List[Dict[str, Any]] = []
    for one_team_id in iterable:
        scores_json = _fetch_lancelot_json_cached(
            f"results/teams/{one_team_id}/session/{sid}/scores",
            f"scores/{one_team_id}_{sid}",
            token,
            directory,
            unpublished=scores_unpublished,
        )
        if all(board.get("contract", "") == "" for board in scores_json):
            if one_team_id == team_id:
                raise ValueError(
                    f"Board contract data is missing for the selected team in session {sid}. "
                    "This tournament's detailed results may not be available through the Lancelot API "
                    "(e.g. some Roy René events)."
                )
            _log(f"Skipping team {one_team_id}: missing contract data.")
            continue
        teams_jsons.extend(scores_json)
    _elapsed_if_slow(f"score download session {sid}", t_scores)

    if not teams_jsons:
        raise ValueError(f"No board score data available for session {sid}.")

    ffdf = json_normalize_api(teams_jsons)
    ffdf = ffdf.with_columns(
        pl.lit(group_id).alias("group_id"),
        pl.lit(sid).alias("session_id"),
    )
    ffdf = ffdf.unique(subset=["board_id", "id"], keep="first")

    df = mlBridgeFFLib.convert_ffdf_lancelot_to_mldf(ffdf)
    df = df.with_columns(
        pl.lit(tournament_date).alias("Date"),
        pl.col("section_name").alias("Section_Name"),
        pl.lit(pair_direction).alias("Pair_Direction"),
    )
    table_number_by_team = dict(zip(teams_df["team_id"].to_list(), teams_df["tableNumber"].to_list()))
    df = df.with_columns(
        pl.when(pl.col("Pair_Direction_Home").eq("NS"))
        .then(pl.col("team_id_home"))
        .otherwise(pl.col("team_id_away"))
        .replace_strict(table_number_by_team, default=None)
        .cast(pl.Int64, strict=False)
        .alias("Pair_Number_NS"),
        pl.when(pl.col("Pair_Direction_Home").eq("EW"))
        .then(pl.col("team_id_home"))
        .otherwise(pl.col("team_id_away"))
        .replace_strict(table_number_by_team, default=None)
        .cast(pl.Int64, strict=False)
        .alias("Pair_Number_EW"),
    )
    if scores_unpublished(teams_jsons):
        df = _fill_organizer_percentages(df, meta, game_entry)
    return LancelotSessionBuild(df=df, meta=meta, ranking_df=teams_df, scores_df=ffdf)


def _fill_organizer_percentages(
    df: pl.DataFrame, meta: LancelotSessionMeta, game_entry: Dict[str, Any]
) -> pl.DataFrame:
    """Bridge+ percentages for a simultaneous FFBridge has not scored yet.

    FFBridge publishes a Bridge+ simultaneous (e.g. Roy René) days later; until
    then every Lancelot percentage is 0. The filled frame carries
    Pct_Source="Bridge+": it is rebuilt on every load and never archived,
    because the field keeps growing as other clubs play the deals.
    """
    series_id = game_entry.get("series_id")
    club = str(game_entry.get("organization_id") or meta.org_id or "")
    if series_id is None or str(series_id) not in bridgeplus.organizer_series_ids():
        return df
    if not meta.player_license_number or not club.isdigit():
        return df
    started = time.time()
    pcts = bridgeplus.club_session_percentages(
        session_date=str(meta.tournament_date)[:10],
        club=club,
        license_number=str(meta.player_license_number),
    )
    _elapsed_if_slow(f"Bridge+ percentages session {meta.session_id}", started)
    if pcts is None:
        _log(f"session {meta.session_id}: FFBridge has no percentages and Bridge+ has no sheet")
        return df
    key = ["Section_Name", "Board", "Pair_Number_NS", "Pair_Number_EW"]
    joined = df.drop(*PCT_COLUMNS).join(
        pcts.rename({"Score_NS": "_bridgeplus_score"}), on=key, how="left"
    )
    missing = joined.filter(pl.col("Pct_NS").is_null()).height
    if missing:
        raise ValueError(
            f"Bridge+ has no result for {missing} of {df.height} tables in session {meta.session_id}"
        )
    clashes = joined.filter(
        pl.col("_bridgeplus_score") != pl.col("Score_NS").cast(pl.Int64)
    ).height
    if clashes:
        raise ValueError(
            f"Bridge+ and FFBridge scores differ on {clashes} tables in session {meta.session_id}"
        )
    _log(f"session {meta.session_id}: percentages from Bridge+ ({df.height} tables)")
    return joined.select(
        *(pl.col(column).cast(df.schema[column]) for column in df.columns),
        pl.lit(PCT_SOURCE_BRIDGEPLUS).alias(PCT_SOURCE_COLUMN),
    )


def reduce_mldf_for_augment(df: pl.DataFrame) -> pl.DataFrame:
    missing = [c for c in CORE_MLDF_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"mldf is missing columns required for augmentation: {missing}")
    return df.select(CORE_MLDF_COLUMNS)


def archived_deals(mldf: pl.DataFrame, session_id: Any, sd_productions: int) -> Optional[pl.DataFrame]:
    """The deals of ``mldf`` that are solved (double dummy, par, simulated tricks) in the game's newest archived copy.

    They are a hand-records cache for ``augment_and_cache_mldf``. A deal is found
    by its cards, dealer and vulnerability: one that FFBridge has corrected since
    is solved again. So are deals simulated with another number of samples.
    """
    root = postmortem_normalized.resolve_hierarchical_dir()
    stored = postmortem_normalized.newest_copy(root, session_id)
    if stored is None:
        return None
    schema = AllHandRecordAugmentations(pl.DataFrame()).hrs_cache_df.schema
    boards = postmortem_normalized.archived_board_columns(root, stored, list(schema))
    if not boards.width:
        return None
    keys = ["PBN", "Dealer", "Vul"]
    solved = (
        boards.cast(dict(schema))
        .filter(
            pl.col("DD_N_C").is_not_null(),
            pl.col("ParScore").is_not_null(),
            pl.col("Probs_Trials") == sd_productions,
        )
        .unique(keys, maintain_order=True)
    )
    # In the order of mldf, and no other deals: the augmented rows then keep their order.
    return mldf.select(keys).unique(maintain_order=True).join(solved, on=keys, how="inner", maintain_order="left")


def augment_and_cache_mldf(
    df: pl.DataFrame,
    session_id: Any,
    player_id: str,
    *,
    cache_dir: Optional[pathlib.Path] = None,
    force: bool = False,
    sd_productions: int = DEFAULT_SD_PRODUCTIONS,
    progress: Any = None,
    lock_func: Optional[Callable[..., Any]] = None,
    write_cache: bool = True,
    hrs_cache_df: Optional[pl.DataFrame] = None,
    sd_lead: Any = None,
    suitc: Any = None,
) -> pl.DataFrame:
    """Reduce to core columns, augment (unless cached), write parquet.

    ``hrs_cache_df`` is a hand-records cache (DD, Par, SD per PBN/Dealer/Vul).
    Deals found there are not solved again; rows with a null ParScore get Par
    recomputed from their cached DD table. ``sd_lead`` (mlBridge SDLeadCache)
    adds the SD_Lead_* columns; ``suitc`` (mlBridgeSuitCLib.SuitCCache) adds
    SC_* and DD_Tricks_Diff_SC.
    """
    if df["Contract"].is_null().all():
        raise ValueError("No Contract data available. Unable to proceed.")
    pct_source = df[PCT_SOURCE_COLUMN][0] if PCT_SOURCE_COLUMN in df.columns else None
    df = reduce_mldf_for_augment(df)
    directory = pathlib.Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
    cache_file = cache_parquet_path(session_id, player_id, directory)
    if write_cache and not force and cached_frame_usable(cache_file):
        loaded = read_cached_frame(cache_file)
        _log(f"loaded {cache_file.name}: shape:{loaded.shape} size:{cache_file.stat().st_size}")
        return loaded

    t_aug = time.time()
    augmenter = AllAugmentations(
        df,
        hrs_cache_df,
        sd_productions=sd_productions,
        progress=progress,
        lock_func=lock_func,
        output_progress=True,
        sd_lead=sd_lead,
        suitc=suitc,
    )
    if sd_lead is None and suitc is None:
        df, _hrs = augmenter.perform_all_augmentations()
    else:
        with _lead_augment_lock:
            df, _hrs = augmenter.perform_all_augmentations()
            if sd_lead is not None:
                sd_lead.flush()  # keep newly solved lead positions
    _elapsed_if_slow(f"augment session {session_id}", t_aug)
    df = deal_check.add_deal_mismatch(df)
    if pct_source is not None:
        df = df.with_columns(pl.lit(pct_source).alias(PCT_SOURCE_COLUMN))

    if write_cache:
        directory.mkdir(parents=True, exist_ok=True)
        df.write_parquet(cache_file)
        _log(f"saved {cache_file.name}: shape:{df.shape} size:{cache_file.stat().st_size}")
    return df


def _bridgeplus_meta(resolved: ResolvedPlayer, entry: Dict[str, Any]) -> LancelotSessionMeta:
    direction = str(entry.get("pair_direction") or "EW")
    return LancelotSessionMeta(
        player_id=resolved.lancelot_id,
        session_id=str(entry["session_id"]),
        partner_id=entry.get("partner_license_number"),
        player_license_number=resolved.license_number,
        partner_license_number=entry.get("partner_license_number"),
        player_name=str(entry.get("player_name") or ""),
        partner_name=str(entry.get("partner_name") or ""),
        group_id=entry.get("group_id"),
        org_id=entry.get("organization_id"),
        tournament_date=entry.get("date"),
        organization_name=entry.get("organization_name"),
        game_description=entry.get("description"),
        team_id=entry.get("pair_number"),
        pair_direction=direction,
        opponent_pair_direction="NS" if direction == "EW" else "EW",
        player_direction=str(entry.get("player_direction") or "E"),
        partner_direction=str(entry.get("partner_direction") or "W"),
        section_name=entry.get("section_name"),
        team_number=entry.get("pair_number"),
        game_url=str(entry.get("results_url") or entry.get("route_url") or ""),
        route_url=entry.get("route_url"),
    )


def _create_organizer_postmortem(
    resolved: ResolvedPlayer,
    game_entry: Dict[str, Any],
    *,
    directory: pathlib.Path,
    cache_file: pathlib.Path,
    force: bool,
    sd_productions: int,
    augment_progress: Any,
    lock_func: Optional[Callable[..., Any]],
    skip_build_if_cached: bool,
    started: datetime,
) -> Dict[str, Any]:
    """Scrape an organizer's pages (Bridge+ or BridgeInterNet) once, then augment like a Lancelot session."""
    source = str(game_entry.get("source"))
    scrape = {"bridgeplus": bridgeplus.scrape_mldf, "bridgeinter": bridgeinter.scrape_mldf}[source]
    meta = _bridgeplus_meta(resolved, game_entry)
    already_cached = skip_build_if_cached and not force and cached_frame_usable(cache_file)
    if already_cached:
        frame = read_cached_frame(cache_file)
    else:
        built = scrape(
            {**game_entry, "player_id": resolved.lancelot_id},
            cache_dir=directory,
        )
        frame = augment_and_cache_mldf(
            built,
            meta.session_id,
            resolved.lancelot_id,
            cache_dir=directory,
            force=force,
            sd_productions=sd_productions,
            progress=augment_progress,
            lock_func=lock_func,
            hrs_cache_df=archived_deals(built, meta.session_id, sd_productions),
            **on_demand_lead_caches(),
        )
    archive_result, hierarchical_result = _archive_frame(
        frame,
        meta.session_id,
        context=_archive_context(meta, game_entry),
        series_id=_entry_archive_context(game_entry).get("series_id"),
        built_at=cache_file.stat().st_mtime if already_cached else None,
    )
    ended = datetime.now()
    _log(
        f"end create session={meta.session_id} status=ok source={source} "
        f"elapsed {(ended - started).total_seconds():.1f}s"
    )
    status = "cached" if already_cached else "ok"
    return {
        "session_id": meta.session_id,
        "player_id": resolved.lancelot_id,
        "player_license_number": resolved.license_number,
        "status": status,
        "cache_file": cache_file.name,
        "archive_file": archive_result["archive_file"],
        "archive_revision": archive_result["revision"],
        "hierarchical_archive": hierarchical_result,
        "meta": meta,
        "df": frame,
        "ranking_df": pl.DataFrame(),
        "scores_df": pl.DataFrame(),
    }


def create_lancelot_postmortem(
    player_id: str,
    session_id: Any,
    game_entry: Dict[str, Any],
    *,
    token: Optional[str] = None,
    cache_dir: Optional[pathlib.Path] = None,
    force: bool = False,
    sd_productions: int = DEFAULT_SD_PRODUCTIONS,
    team_progress: Optional[TeamProgress] = None,
    augment_progress: Any = None,
    lock_func: Optional[Callable[..., Any]] = None,
    skip_build_if_cached: bool = False,
) -> Dict[str, Any]:
    """Build, augment, and cache one Lancelot session. Returns a result dict."""
    directory = pathlib.Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
    resolved = resolve_player(str(player_id), token=token)
    cache_file = cache_parquet_path(session_id, resolved.lancelot_id, directory)
    started = datetime.now()
    _log(
        f"start create session={session_id} player={resolved.lancelot_id} "
        f"at {started.isoformat(timespec='seconds')}"
    )

    if game_entry.get("source") in ("bridgeplus", "bridgeinter"):
        return _create_organizer_postmortem(
            resolved,
            game_entry,
            directory=directory,
            cache_file=cache_file,
            force=force,
            sd_productions=sd_productions,
            augment_progress=augment_progress,
            lock_func=lock_func,
            skip_build_if_cached=skip_build_if_cached,
            started=started,
        )

    if skip_build_if_cached and not force and cached_frame_usable(cache_file):
        meta, _, _ = lancelot_session_meta(
            resolved.reference, session_id, game_entry, token=token, cache_dir=directory
        )
        archive_result, hierarchical_result = _archive_frame(
            read_cached_frame(cache_file),
            session_id,
            context=_archive_context(meta, game_entry),
            series_id=_entry_archive_context(game_entry).get("series_id"),
            built_at=cache_file.stat().st_mtime,
        )
        _log(f"end create session={session_id} status=cached")
        return {
            "session_id": str(session_id),
            "player_id": resolved.lancelot_id,
            "player_license_number": resolved.license_number,
            "status": "cached",
            "cache_file": cache_file.name,
            "archive_file": archive_result["archive_file"],
            "archive_revision": archive_result["revision"],
            "hierarchical_archive": hierarchical_result,
            "meta": meta,
            "df": None,
        }

    built = build_lancelot_session_mldf(
        resolved.reference,
        session_id,
        game_entry,
        token=token,
        cache_dir=directory,
        team_progress=team_progress,
    )
    df = augment_and_cache_mldf(
        built.df,
        built.meta.session_id,
        built.meta.player_id,
        cache_dir=directory,
        force=force,
        sd_productions=sd_productions,
        progress=augment_progress,
        lock_func=lock_func,
        hrs_cache_df=archived_deals(built.df, built.meta.session_id, sd_productions),
        **on_demand_lead_caches(),
    )
    archive_result, hierarchical_result = _archive_frame(
        df,
        built.meta.session_id,
        context=_archive_context(built.meta, game_entry),
        series_id=_entry_archive_context(game_entry).get("series_id"),
    )
    ended = datetime.now()
    _log(
        f"end create session={built.meta.session_id} status=ok "
        f"elapsed {(ended - started).total_seconds():.1f}s"
    )
    return {
        "session_id": built.meta.session_id,
        "player_id": built.meta.player_id,
        "player_license_number": built.meta.player_license_number,
        "status": "ok",
        "cache_file": cache_parquet_path(built.meta.session_id, built.meta.player_id, directory).name,
        "archive_file": archive_result["archive_file"],
        "archive_revision": archive_result["revision"],
        "hierarchical_archive": hierarchical_result,
        "meta": built.meta,
        "df": df,
        "ranking_df": built.ranking_df,
        "scores_df": built.scores_df,
    }


# ---------------------------------------------------------------------------
# MCP generate (single session or date window, with background jobs)
# ---------------------------------------------------------------------------


@dataclass
class GenerateJob:
    job_id: str
    status: str
    player_id: str
    player_license_number: Optional[str]
    requested_id: str
    session_ids: List[str]
    force: bool
    started_at: str
    session_entries: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    finished_at: Optional[str] = None
    error: Optional[str] = None
    continue_on_error: bool = True
    results: List[Dict[str, Any]] = field(default_factory=list)
    failed_session_ids: List[str] = field(default_factory=list)
    progress: Dict[str, Any] = field(default_factory=dict)
    owner_id: Optional[str] = None
    heartbeat_at: Optional[str] = None
    updated_at: Optional[str] = None
    recovery_count: int = 0
    session_attempts: Dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


_PROCESS_INSTANCE_ID = f"{os.getpid()}-{uuid.uuid4().hex[:12]}"
_ACTIVE_JOB_STATUSES = {"started", "queued", "running", "recovering"}
_RUNNING_JOB_STATUSES = {"started", "running", "recovering"}
_JOB_LEASE_SECONDS = float(os.environ.get("FFBRIDGE_JOB_LEASE_SECONDS", "20"))
_JOB_HEARTBEAT_SECONDS = float(os.environ.get("FFBRIDGE_JOB_HEARTBEAT_SECONDS", "5"))
_MAX_SESSION_PROCESS_ATTEMPTS = int(
    os.environ.get("FFBRIDGE_MAX_SESSION_PROCESS_ATTEMPTS", "3")
)
_MAX_CONCURRENT_GENERATE_JOBS = int(
    os.environ.get("FFBRIDGE_MAX_CONCURRENT_GENERATE_JOBS", "1")
)
_JOB_STORE_DIRNAME = "generate_jobs"
if _JOB_HEARTBEAT_SECONDS <= 0 or _JOB_LEASE_SECONDS <= _JOB_HEARTBEAT_SECONDS:
    raise ValueError(
        "FFBRIDGE_JOB_LEASE_SECONDS must be greater than the positive "
        "FFBRIDGE_JOB_HEARTBEAT_SECONDS."
    )
if _MAX_SESSION_PROCESS_ATTEMPTS < 1 or _MAX_CONCURRENT_GENERATE_JOBS < 1:
    raise ValueError(
        "FFBRIDGE_MAX_SESSION_PROCESS_ATTEMPTS and "
        "FFBRIDGE_MAX_CONCURRENT_GENERATE_JOBS must be positive."
    )

_jobs_lock = threading.RLock()
_jobs: Dict[str, GenerateJob] = {}
_job_threads: Dict[str, threading.Thread] = {}
_job_store_dirs: Dict[str, pathlib.Path] = {}
_recovery_dirs: set[pathlib.Path] = set()
_recovery_monitor: Optional[threading.Thread] = None
_recovery_stop = threading.Event()


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_now_iso() -> str:
    return _utc_now().isoformat(timespec="seconds")


def _job_store_dir(cache_dir: Optional[pathlib.Path] = None) -> pathlib.Path:
    directory = pathlib.Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
    return directory / _JOB_STORE_DIRNAME


def _valid_job_id(job_id: str) -> bool:
    return bool(job_id) and all(character.isalnum() or character in "-_" for character in job_id)


def _job_file(job_id: str, cache_dir: Optional[pathlib.Path] = None) -> pathlib.Path:
    if not _valid_job_id(job_id):
        raise KeyError(f"Unknown generate job_id {job_id}")
    return _job_store_dir(cache_dir) / f"{job_id}.json"


def _persist_job(job: GenerateJob, cache_dir: pathlib.Path) -> None:
    now = _utc_now_iso()
    with _jobs_lock:
        job.updated_at = now
        if job.status in _RUNNING_JOB_STATUSES and job.owner_id == _PROCESS_INSTANCE_ID:
            job.heartbeat_at = now
        payload = job.as_dict()
        store_dir = _job_store_dir(cache_dir)
        store_dir.mkdir(parents=True, exist_ok=True)
        path = store_dir / f"{job.job_id}.json"
        temporary = store_dir / (
            f".{job.job_id}.{_PROCESS_INSTANCE_ID}.{threading.get_ident()}.tmp"
        )
        temporary.write_text(
            json.dumps(payload, indent=2, default=str),
            encoding="utf-8",
        )
        os.replace(temporary, path)
        _jobs[job.job_id] = job
        _job_store_dirs[job.job_id] = pathlib.Path(cache_dir)


def _load_job_file(path: pathlib.Path) -> GenerateJob:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return GenerateJob(**payload)


def _heartbeat_age_seconds(job: GenerateJob) -> float:
    if not job.heartbeat_at:
        return float("inf")
    try:
        heartbeat = datetime.fromisoformat(job.heartbeat_at)
    except ValueError:
        return float("inf")
    if heartbeat.tzinfo is None:
        heartbeat = heartbeat.replace(tzinfo=timezone.utc)
    return max(0.0, (_utc_now() - heartbeat).total_seconds())


def _remaining_session_ids(job: GenerateJob) -> List[str]:
    completed = {
        str(result.get("session_id"))
        for result in job.results
        if result.get("session_id") is not None
    }
    return [session_id for session_id in job.session_ids if session_id not in completed]


def _thread_active(thread: Optional[threading.Thread]) -> bool:
    return thread is not None and (thread.is_alive() or thread.ident is None)


def generate_status(job_id: str) -> Dict[str, Any]:
    if not _valid_job_id(job_id):
        raise KeyError(f"Unknown generate job_id {job_id}")
    with _jobs_lock:
        memory_job = _jobs.get(job_id)
        cache_dir = _job_store_dirs.get(job_id, DEFAULT_CACHE_DIR)
        local_thread = _job_threads.get(job_id)
    if (
        memory_job is not None
        and memory_job.owner_id == _PROCESS_INSTANCE_ID
        and _thread_active(local_thread)
    ):
        return memory_job.as_dict()

    path = _job_file(job_id, cache_dir)
    if not path.is_file() and pathlib.Path(cache_dir) != DEFAULT_CACHE_DIR:
        path = _job_file(job_id, DEFAULT_CACHE_DIR)
    if not path.is_file():
        raise KeyError(f"Unknown generate job_id {job_id}")
    job = _load_job_file(path)
    with _jobs_lock:
        _jobs[job.job_id] = job
        _job_store_dirs[job.job_id] = path.parent.parent
    return job.as_dict()

def _select_sessions_to_generate(
    resolved: ResolvedPlayer,
    token: Optional[str],
    session_id: Optional[str],
    date_from: Optional[str],
    date_to: Optional[str],
    cache_dir: pathlib.Path,
    session_entry: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    if session_entry is not None:
        entry = dict(session_entry)
        entry_sid = str(entry.get("session_id") or "").strip()
        requested_sid = str(session_id or "").strip()
        if not entry_sid or requested_sid.lower() == "latest" or entry_sid != requested_sid:
            raise ValueError(
                "A live session entry must have the explicitly requested session_id."
            )
        return [entry]

    listed = list_source_sessions(
        resolved.reference,
        date_from=date_from,
        date_to=date_to,
        token=token,
        cache_dir=cache_dir,
    )
    sessions: List[Dict[str, Any]] = listed["sessions"]
    if session_id is not None:
        sid = str(session_id).strip()
        if sid.lower() == "latest":
            sid = ""
            session_id = None
        else:
            match = [s for s in sessions if s["session_id"] == sid]
            if not match:
                raise ValueError(
                    f"Session {sid} not found in playable Lancelot games for "
                    f"player {resolved.lancelot_id}."
                )
            return match
    if session_id is None and date_from is None and date_to is None:
        if not sessions:
            raise ValueError(f"No playable Lancelot sessions for player {resolved.lancelot_id}.")
        return [sessions[0]]
    if not sessions:
        raise ValueError(
            f"No playable Lancelot sessions for player {resolved.lancelot_id} "
            f"in {date_from or '...'}..{date_to or '...'}."
        )
    return sessions


def _session_result_row(
    *,
    session_id: str,
    player_id: str,
    status: str,
    cache_file: Optional[str] = None,
    archive_file: Optional[str] = None,
    archive_revision: Optional[str] = None,
    error: Optional[str] = None,
    meta: Any = None,
) -> Dict[str, Any]:
    return {
        "session_id": session_id,
        "player_id": player_id,
        "status": status,
        "cache_file": cache_file,
        "archive_file": archive_file,
        "archive_revision": archive_revision,
        "error": error,
        "meta": asdict(meta) if meta is not None and not isinstance(meta, dict) else meta,
    }


def _job_heartbeat_loop(
    job: GenerateJob,
    cache_dir: pathlib.Path,
    stop: threading.Event,
) -> None:
    while not stop.wait(_JOB_HEARTBEAT_SECONDS):
        with _jobs_lock:
            if job.status not in _RUNNING_JOB_STATUSES:
                return
        try:
            _persist_job(job, cache_dir)
        except Exception as exc:
            _log(f"generate job {job.job_id} heartbeat failed: {exc}")


def _run_generate_job(
    job: GenerateJob,
    auth: LancelotAuth,
    cache_dir: pathlib.Path,
    force: bool,
) -> None:
    heartbeat_stop = threading.Event()
    heartbeat_thread = threading.Thread(
        target=_job_heartbeat_loop,
        args=(job, cache_dir, heartbeat_stop),
        name=f"ffbridge-heartbeat-{job.job_id[:8]}",
        daemon=True,
    )
    with _jobs_lock:
        job.owner_id = _PROCESS_INSTANCE_ID
        job.status = "running"
        job.finished_at = None
        job.error = None
        total = job.progress.get("total") or (len(job.results) + len(job.session_ids))
        job.progress = {
            "done": len(job.results),
            "total": total,
            "current_session_id": job.progress.get("current_session_id"),
        }
    _persist_job(job, cache_dir)
    heartbeat_thread.start()
    aborted = False
    try:
        listed = list_source_sessions(
            f"lancelot:{job.player_id}",
            token=auth.token,
            cache_dir=cache_dir,
        )
        by_id = {s["session_id"]: s for s in listed["sessions"]}
        by_id.update(job.session_entries)
        remaining = _remaining_session_ids(job)
        for sid in tqdm(remaining, desc="Generating postmortems"):
            with _jobs_lock:
                prior_attempts = job.session_attempts.get(sid, 0)
                job.progress["current_session_id"] = sid
                if prior_attempts >= _MAX_SESSION_PROCESS_ATTEMPTS:
                    err = (
                        f"Session {sid} abandoned after {prior_attempts} interrupted "
                        "process attempts."
                    )
                    if sid not in job.failed_session_ids:
                        job.failed_session_ids.append(sid)
                    job.results.append(
                        _session_result_row(
                            session_id=sid,
                            player_id=job.player_id,
                            status="error",
                            error=err,
                        )
                    )
                    job.progress["done"] = len(job.results)
                    _persist_job(job, cache_dir)
                    if not job.continue_on_error:
                        job.status = "error"
                        job.error = err
                        aborted = True
                        break
                    continue
                job.session_attempts[sid] = prior_attempts + 1
            _persist_job(job, cache_dir)
            try:
                try:
                    entry = by_id.get(sid)
                    if entry is None:
                        raise ValueError(f"Session {sid} disappeared from the Lancelot game list.")
                    result = create_lancelot_postmortem(
                        f"lancelot:{job.player_id}",
                        sid,
                        entry,
                        token=auth.token,
                        cache_dir=cache_dir,
                        force=force,
                        skip_build_if_cached=True,
                    )
                    with _jobs_lock:
                        job.results.append(
                            _session_result_row(
                                session_id=result["session_id"],
                                player_id=result["player_id"],
                                status=result["status"],
                                cache_file=result["cache_file"],
                                archive_file=result.get("archive_file"),
                                archive_revision=result.get("archive_revision"),
                                meta=result.get("meta"),
                            )
                        )
                except Exception as e:
                    err = str(e)
                    _log(f"generate job {job.job_id} session {sid} failed: {err}")
                    with _jobs_lock:
                        if sid not in job.failed_session_ids:
                            job.failed_session_ids.append(sid)
                        job.results.append(
                            _session_result_row(
                                session_id=sid,
                                player_id=job.player_id,
                                status="error",
                                error=err,
                            )
                        )
                        if not job.continue_on_error:
                            job.status = "error"
                            job.error = err
                            aborted = True
                            break
            finally:
                with _jobs_lock:
                    job.progress["done"] = len(job.results)
                _persist_job(job, cache_dir)
        if not aborted:
            any_ok = any(r.get("status") in ("ok", "cached") for r in job.results)
            if job.failed_session_ids and any_ok:
                job.status = "completed"
            elif any_ok:
                job.status = "ok"
            else:
                job.status = "error"
                job.error = job.error or "All sessions failed."
    except Exception as e:
        job.status = "error"
        job.error = str(e)
        _log(f"generate job {job.job_id} failed: {e}")
    finally:
        heartbeat_stop.set()
        with _jobs_lock:
            job.finished_at = _utc_now_iso()
            job.progress["current_session_id"] = None
        _persist_job(job, cache_dir)


def _start_job_thread(
    job: GenerateJob,
    auth: LancelotAuth,
    cache_dir: pathlib.Path,
) -> Optional[threading.Thread]:
    thread = threading.Thread(
        target=_run_generate_job,
        args=(job, auth, cache_dir, job.force),
        name=f"ffbridge-generate-{job.job_id[:8]}",
        daemon=True,
    )
    with _jobs_lock:
        running_threads = [
            existing_thread
            for job_id, existing_thread in _job_threads.items()
            if job_id != job.job_id
            and _thread_active(existing_thread)
        ]
        if len(running_threads) >= _MAX_CONCURRENT_GENERATE_JOBS:
            job.status = "queued"
            job.owner_id = None
            job.heartbeat_at = None
            _persist_job(job, cache_dir)
            return None
        _jobs[job.job_id] = job
        _job_threads[job.job_id] = thread
        _job_store_dirs[job.job_id] = pathlib.Path(cache_dir)
    thread.start()
    return thread


def _load_jobs_from_store(cache_dir: pathlib.Path) -> List[GenerateJob]:
    store_dir = _job_store_dir(cache_dir)
    if not store_dir.is_dir():
        return []
    jobs: List[GenerateJob] = []
    for path in store_dir.glob("*.json"):
        try:
            job = _load_job_file(path)
        except Exception as exc:
            _log(f"ignoring unreadable generate job {path.name}: {exc}")
            continue
        with _jobs_lock:
            local_thread = _job_threads.get(job.job_id)
            memory_job = _jobs.get(job.job_id)
            if _thread_active(local_thread) and memory_job is not None:
                job = memory_job
            else:
                _jobs[job.job_id] = job
            _job_store_dirs[job.job_id] = pathlib.Path(cache_dir)
        jobs.append(job)
    return jobs


def _recover_jobs_once(cache_dir: pathlib.Path) -> None:
    jobs = _load_jobs_from_store(cache_dir)
    foreign_live_job = any(
        job.status in _RUNNING_JOB_STATUSES
        and job.owner_id not in (None, _PROCESS_INSTANCE_ID)
        and _heartbeat_age_seconds(job) < _JOB_LEASE_SECONDS
        for job in jobs
    )
    if foreign_live_job:
        return
    for job in jobs:
        if job.status not in _ACTIVE_JOB_STATUSES:
            continue
        with _jobs_lock:
            local_thread = _job_threads.get(job.job_id)
            running_threads = [
                thread for thread in _job_threads.values() if _thread_active(thread)
            ]
        if _thread_active(local_thread):
            continue
        if len(running_threads) >= _MAX_CONCURRENT_GENERATE_JOBS:
            return
        if (
            job.owner_id != _PROCESS_INSTANCE_ID
            and _heartbeat_age_seconds(job) < _JOB_LEASE_SECONDS
        ):
            continue
        try:
            auth = ensure_lancelot_auth()
            with _jobs_lock:
                job.owner_id = _PROCESS_INSTANCE_ID
                if job.status == "queued":
                    job.status = "started"
                else:
                    job.status = "recovering"
                    job.recovery_count += 1
            _persist_job(job, cache_dir)
            _log(
                f"recovering generate job {job.job_id} "
                f"remaining={len(_remaining_session_ids(job))}"
            )
            _start_job_thread(job, auth, cache_dir)
        except Exception as exc:
            with _jobs_lock:
                job.error = f"Recovery deferred: {exc}"
            try:
                _persist_job(job, cache_dir)
            except Exception as persist_exc:
                _log(
                    f"could not persist recovery error for job {job.job_id}: "
                    f"{persist_exc}"
                )
            _log(f"could not recover generate job {job.job_id}: {exc}")


def _recovery_monitor_loop() -> None:
    while not _recovery_stop.wait(_JOB_HEARTBEAT_SECONDS):
        with _jobs_lock:
            directories = list(_recovery_dirs)
        for directory in directories:
            _recover_jobs_once(directory)


def initialize_generate_jobs(
    cache_dir: Optional[pathlib.Path] = None,
) -> None:
    global _recovery_monitor
    directory = pathlib.Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
    _job_store_dir(directory).mkdir(parents=True, exist_ok=True)
    with _jobs_lock:
        _recovery_dirs.add(directory)
    _load_jobs_from_store(directory)
    with _jobs_lock:
        if _recovery_monitor is None or not _recovery_monitor.is_alive():
            _recovery_stop.clear()
            _recovery_monitor = threading.Thread(
                target=_recovery_monitor_loop,
                name="ffbridge-job-recovery",
                daemon=True,
            )
            _recovery_monitor.start()


def shutdown_generate_jobs() -> None:
    _recovery_stop.set()


def _active_job_for_player(
    player_id: str,
    session_ids: set[str],
    cache_dir: pathlib.Path,
) -> Optional[GenerateJob]:
    """The player's newest unfinished job that will still build all of ``session_ids``."""
    active = [
        job
        for job in _load_jobs_from_store(cache_dir)
        if job.player_id == player_id
        and job.status in _ACTIVE_JOB_STATUSES
        and session_ids <= {str(session_id) for session_id in _remaining_session_ids(job)}
    ]
    if not active:
        return None
    return max(active, key=lambda job: job.updated_at or job.started_at)


def generate_health(
    cache_dir: Optional[pathlib.Path] = None,
    *,
    include_files: bool = True,
) -> Dict[str, Any]:
    """Return current writer state plus separately labeled error history.

    ``last_error`` is populated only when the latest job failed. Historical
    failures remain available under ``most_recent_error`` with job and time.
    ``include_files`` false uses the in-memory jobs only. /health uses that
    so a group run cannot make the probe stat every cache and archive file.
    """
    directory = pathlib.Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
    if include_files:
        jobs = _load_jobs_from_store(directory)
    else:
        with _jobs_lock:
            jobs = list(_jobs.values())
    active = [job for job in jobs if job.status in _ACTIVE_JOB_STATUSES]
    running = [job for job in active if job.status in _RUNNING_JOB_STATUSES]
    queued = [job for job in active if job.status == "queued"]
    latest = max(jobs, key=lambda job: job.updated_at or job.started_at) if jobs else None
    errors = [
        job
        for job in jobs
        if job.error or any(result.get("error") for result in job.results)
    ]
    latest_error = (
        max(errors, key=lambda job: job.updated_at or job.started_at)
        if errors
        else None
    )
    latest_error_detail = latest_error.error if latest_error else None
    if latest_error is not None and latest_error_detail is None:
        result_errors = [
            result.get("error")
            for result in latest_error.results
            if result.get("error")
        ]
        latest_error_detail = result_errors[-1] if result_errors else None
    active_error = (
        latest_error
        if latest is not None
        and latest_error is not None
        and latest_error.job_id == latest.job_id
        and latest.status == "error"
        else None
    )
    active_error_detail = latest_error_detail if active_error else None
    most_recent_error_at = (
        (latest_error.updated_at or latest_error.started_at)
        if latest_error
        else None
    )
    latest_parquet = None
    if include_files and directory.is_dir():
        parquet_files = list(directory.glob("df-*.parquet"))
        latest_parquet = (
            max(parquet_files, key=lambda path: path.stat().st_mtime)
            if parquet_files
            else None
        )
    return {
        "process_id": _PROCESS_INSTANCE_ID,
        "jobs_running": len(running),
        "jobs_queued": len(queued),
        "jobs_local_running": sum(
            1 for job in running if job.owner_id == _PROCESS_INSTANCE_ID
        ),
        "jobs_recovery_pending": sum(
            1
            for job in active
            if job.owner_id != _PROCESS_INSTANCE_ID
            and _heartbeat_age_seconds(job) < _JOB_LEASE_SECONDS
        ),
        "last_job_id": latest.job_id if latest else None,
        "last_job_status": latest.status if latest else None,
        "last_error": active_error_detail,
        "last_error_job_id": active_error.job_id if active_error else None,
        "most_recent_error": latest_error_detail,
        "most_recent_error_job_id": latest_error.job_id if latest_error else None,
        "most_recent_error_at": most_recent_error_at,
        "last_parquet_write_at": (
            datetime.fromtimestamp(latest_parquet.stat().st_mtime, tz=timezone.utc).isoformat(
                timespec="seconds"
            )
            if latest_parquet
            else None
        ),
    }


def generate_postmortems(
    player_id: str,
    session_id: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    force: bool = False,
    continue_on_error: Optional[bool] = None,
    *,
    cache_dir: Optional[pathlib.Path] = None,
    session_entry: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Create postmortem parquet(s). Returns immediately with a job_id when work is needed.

    Games that are ready are returned as cached even while another job of the
    player runs. A running job is reused only when it will build the asked games.

    continue_on_error defaults to True for date-range jobs and False for a
    single session_id so one bad club result does not abort a 2025–2026 run.
    """
    started = datetime.now()
    _log(f"start generate player={player_id} session={session_id} at {started.isoformat(timespec='seconds')}")
    directory = pathlib.Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
    initialize_generate_jobs(directory)
    lookup_session = str(session_id or "").strip()
    if lookup_session.lower() == "latest":
        lookup_session = ""
    resolved = resolve_player(player_id, session_id=lookup_session or None)
    if continue_on_error is None:
        continue_on_error = date_from is not None or date_to is not None
    sessions = _select_sessions_to_generate(
        resolved,
        None,
        session_id,
        date_from,
        date_to,
        directory,
        session_entry=session_entry,
    )

    cached_results = []
    to_build = []
    for entry in sessions:
        path = cache_parquet_path(entry["session_id"], resolved.lancelot_id, directory)
        if not force and cached_frame_usable(path):
            cached_frame = read_cached_frame(path)
            archive_result, hierarchical_result = _archive_frame(
                cached_frame,
                entry["session_id"],
                context=_entry_archive_context(entry),
                series_id=_entry_archive_context(entry).get("series_id"),
                built_at=path.stat().st_mtime,
            )
            cached_results.append(
                {
                    "session_id": entry["session_id"],
                    "player_id": resolved.lancelot_id,
                    "status": "cached",
                    "cache_file": path.name,
                    "archive_file": archive_result["archive_file"],
                    "archive_revision": archive_result["revision"],
                    "hierarchical_archive": hierarchical_result,
                }
            )
        else:
            to_build.append(entry)

    if not to_build:
        _log(f"end generate player={resolved.lancelot_id} status=cached count={len(cached_results)}")
        first = cached_results[0]
        payload: Dict[str, Any] = {
            "player_id": resolved.lancelot_id,
            "player_license_number": resolved.license_number,
            "requested_id": resolved.requested_id,
            "status": "cached",
            "session_id": first["session_id"] if len(cached_results) == 1 else None,
            "cache_file": first["cache_file"] if len(cached_results) == 1 else None,
            "sessions": cached_results,
            "count": len(cached_results),
        }
        return payload

    asked = {str(entry["session_id"]) for entry in to_build}
    active_job = _active_job_for_player(resolved.lancelot_id, asked, directory)
    if active_job is not None:
        pending = _remaining_session_ids(active_job)
        _log(
            f"reuse generate job {active_job.job_id} player={resolved.lancelot_id} "
            f"pending={len(pending)}"
        )
        return {
            "player_id": active_job.player_id,
            "player_license_number": active_job.player_license_number,
            "requested_id": resolved.requested_id,
            "status": active_job.status,
            "job_id": active_job.job_id,
            "session_id": asked.pop() if len(asked) == 1 else None,
            "cache_file": None,
            "sessions": list(active_job.results),
            "pending_session_ids": pending,
            "count": active_job.progress.get(
                "total", len(active_job.results) + len(pending)
            ),
            "reused_job": True,
        }

    auth = ensure_lancelot_auth()
    job_id = uuid.uuid4().hex
    job = GenerateJob(
        job_id=job_id,
        status="started",
        player_id=resolved.lancelot_id,
        player_license_number=resolved.license_number,
        requested_id=resolved.requested_id,
        session_ids=[s["session_id"] for s in to_build],
        force=force,
        started_at=_utc_now_iso(),
        session_entries={
            str(entry["session_id"]): dict(entry)
            for entry in to_build
        },
        continue_on_error=bool(continue_on_error),
        results=list(cached_results),
        progress={"done": len(cached_results), "total": len(cached_results) + len(to_build)},
        owner_id=_PROCESS_INSTANCE_ID,
    )
    _persist_job(job, directory)
    _start_job_thread(job, auth, directory)
    _log(f"started generate job {job_id} sessions={job.session_ids}")
    return {
        "player_id": resolved.lancelot_id,
        "player_license_number": resolved.license_number,
        "requested_id": resolved.requested_id,
        "status": job.status,
        "job_id": job_id,
        "session_id": job.session_ids[0] if len(job.session_ids) == 1 else None,
        "cache_file": None,
        "sessions": cached_results,
        "pending_session_ids": job.session_ids,
        "count": len(cached_results) + len(to_build),
    }
