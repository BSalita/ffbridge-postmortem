"""Fast live/indexed lookup of an FFBridge player's latest game."""
from __future__ import annotations

import re
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from functools import lru_cache
from typing import Any, Container, Dict, Iterable, List, Optional

import requests

import ffbridge_places as places
import ffbridge_postmortem_create as create


_SIMULTANEOUS_PAGE_TTL_S = 300
_simultaneous_page_cache: Dict[tuple[int, int], tuple[float, Dict[str, Any]]] = {}
_simultaneous_page_cache_lock = threading.Lock()


_CLUB_CATALOG_LOCK = threading.Lock()
_CLUB_CATALOG: Optional[List[Dict[str, Any]]] = None
_GROUP_URL_RE = re.compile(r"/groups/(\d+)")
# A game that FFBridge answers with an error is skipped and named in game_errors. More of
# them mean that FFBridge has a problem, not the games.
MAX_UNREADABLE_GAMES = 5

# (session, license) of players who did not play in a game, until when. The page asks for a
# player's games and then for the latest one: FFBridge gets the same question only once.
_ABSENT_TTL_S = 600
_absent: Dict[tuple[str, str], float] = {}
_absent_lock = threading.Lock()

_MOMENTS = {
    "A": "Après-midi",
    "M": "Matin",
    "S": "Soir",
    "E": "Soir",
}


def _text(value: Any) -> str:
    normalized = unicodedata.normalize("NFKD", str(value or ""))
    return " ".join(
        "".join(c for c in normalized if not unicodedata.combining(c))
        .casefold()
        .split()
    )


def _date(value: Any) -> Optional[str]:
    return str(value)[:10] if value else None


def _person_name(person: Dict[str, Any]) -> str:
    last = str(person.get("lastName") or "").strip().upper()
    first = str(person.get("firstName") or "").strip()
    return " ".join(part for part in (last, first) if part)


def _lineup_person(value: Any) -> Dict[str, Any]:
    """Keep visitor name strings in their published seat; do not drop the chair."""
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip():
        return {"lastName": value.strip(), "firstName": ""}
    return {}


def _player_matches(person: Dict[str, Any], resolved: create.ResolvedPlayer) -> bool:
    return str(person.get("id")) == resolved.lancelot_id


def _ordinal(number: int) -> str:
    if 10 <= number % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(number % 10, "th")
    return f"{number}{suffix}"


def _percentage(value: Any) -> str:
    return f"{float(value):.2f}".replace(".", ",")


def _club_catalog() -> List[Dict[str, Any]]:
    global _CLUB_CATALOG
    with _CLUB_CATALOG_LOCK:
        if _CLUB_CATALOG is not None:
            return _CLUB_CATALOG
        def load_page(page: int) -> Dict[str, Any]:
            return create.mlBridgeFFLib.lancelot_get(
                "results/search/",
                params={
                    "competitionType": "club",
                    "searchSeason": "current",
                    "currentPage": page,
                },
            )

        first = load_page(1)
        total_pages = int((first.get("pagination") or {}).get("total_pages") or 1)
        with ThreadPoolExecutor(max_workers=8) as executor:
            responses = [
                first,
                *executor.map(load_page, range(2, min(total_pages, 100) + 1)),
            ]
        rows: List[Dict[str, Any]] = []
        for response in responses:
            for stade in response.get("items", []):
                organization = stade.get("organization") or {}
                for phase in stade.get("phases") or []:
                    for group in phase.get("groups") or []:
                        rows.append(
                            {
                                "group_id": str(group["id"]),
                                "club_id": (
                                    str(organization["id"])
                                    if organization.get("id") is not None
                                    else None
                                ),
                                "club_migration_id": (
                                    str(organization["migrationId"])
                                    if organization.get("migrationId") is not None
                                    else None
                                ),
                                "club_code": str(organization.get("ffbCode") or ""),
                                "club_name": str(
                                    organization.get("name")
                                    or organization.get("label")
                                    or ""
                                ),
                            }
                        )
        _CLUB_CATALOG = rows
        return rows


@lru_cache(maxsize=4096)
def _direct_group(token: str) -> Optional[Dict[str, Any]]:
    match = _GROUP_URL_RE.search(token)
    group_id = match.group(1) if match else token if token.isdigit() else None
    if group_id is None or len(group_id) > 6:
        return None
    try:
        group = create.mlBridgeFFLib.lancelot_get(
            f"competitions/groups/{group_id}"
        )
    except requests.HTTPError as exc:
        if exc.response is not None and exc.response.status_code == 404:
            return None
        raise
    stade = ((group.get("phase") or {}).get("stade") or {})
    organization = stade.get("organization") or {}
    season = (
        (stade.get("competitionDivision") or {}).get("season")
        or stade.get("season")
        or {}
    )
    return {
        "group_id": group_id,
        "season_id": (
            int(season["id"]) if season.get("id") is not None else None
        ),
        "season_label": season.get("label"),
        "club_id": (
            str(organization["id"]) if organization.get("id") is not None else None
        ),
        "club_migration_id": (
            str(organization["migrationId"])
            if organization.get("migrationId") is not None
            else None
        ),
        "club_code": str(organization.get("ffbCode") or ""),
        "club_name": str(
            organization.get("name") or organization.get("label") or ""
        ),
    }


def resolve_clubs(clubs: Optional[List[str]]) -> List[Dict[str, Any]]:
    """Resolve group URLs/IDs, club codes, internal IDs, or exact club names."""
    resolved: List[Dict[str, Any]] = []
    for raw in clubs or []:
        token = str(raw).strip()
        if not token:
            continue
        direct = _direct_group(token)
        if direct is not None:
            resolved.append(direct)
            continue
        normalized = _text(token)
        matches = [
            row
            for row in _club_catalog()
            if normalized
            in {
                _text(row["club_name"]),
                _text(row["club_code"]),
                _text(row["club_id"]),
                _text(row["club_migration_id"]),
            }
        ]
        if not matches:
            raise ValueError(f"Unknown current-season FFBridge club {token!r}")
        # results/search omits season metadata and may return the club's groups
        # from several seasons despite searchSeason=current. Resolve the small
        # matched set to full group records before selecting the newest season.
        with ThreadPoolExecutor(max_workers=min(8, len(matches))) as executor:
            detailed_matches = list(
                executor.map(
                    lambda row: _direct_group(str(row["group_id"])),
                    matches,
                )
            )
        matches = [row for row in detailed_matches if row is not None]
        if not matches:
            raise ValueError(
                f"No usable current-season FFBridge groups for club {token!r}"
            )
        season_ids = [
            int(row["season_id"])
            for row in matches
            if row.get("season_id") is not None
        ]
        if season_ids:
            latest_season_id = max(season_ids)
            matches = [
                row
                for row in matches
                if row.get("season_id") == latest_season_id
            ]
        club_keys = {(row["club_code"], row["club_name"]) for row in matches}
        if len(club_keys) > 1:
            raise ValueError(
                f"Ambiguous FFBridge club {token!r}; provide its club code or group URL"
            )
        resolved.extend(matches)
    return list({row["group_id"]: row for row in resolved}.values())


def _clear_simultaneous_page_cache() -> None:
    with _simultaneous_page_cache_lock:
        _simultaneous_page_cache.clear()


def _cached_simultaneous_page(lancelot_series_id: int, page: int) -> Dict[str, Any]:
    key = (int(lancelot_series_id), int(page))
    now = time.monotonic()
    with _simultaneous_page_cache_lock:
        hit = _simultaneous_page_cache.get(key)
        if hit is not None and hit[0] > now:
            return hit[1]
    response = create.mlBridgeFFLib.get_simultaneous_sessions_page(
        lancelot_series_id,
        page=page,
        per_page=80,
    )
    with _simultaneous_page_cache_lock:
        _simultaneous_page_cache[key] = (now + _SIMULTANEOUS_PAGE_TTL_S, response)
    return response


def _series_sessions(
    lancelot_series_id: int,
    migration_series_id: int,
    date_from: str,
    date_to: str,
) -> List[Dict[str, Any]]:
    sessions: List[Dict[str, Any]] = []
    for page in range(1, 21):
        response = _cached_simultaneous_page(lancelot_series_id, page)
        items = response.get("items") or []
        dates = [parsed for item in items if (parsed := _date(item.get("date")))]
        for item in items:
            session_date = _date(item.get("date"))
            if not session_date or not date_from <= session_date <= date_to:
                continue
            session_id = item.get("id")
            if session_id is None:
                continue
            sessions.append(
                {
                    "session_id": str(session_id),
                    "date": session_date,
                    "raw_date": item.get("date"),
                    "session_label": item.get("label") or "",
                    "moment": item.get("moment"),
                    "series_id": migration_series_id,
                    "lancelot_series_id": lancelot_series_id,
                    "group_id": None,
                    "club_code": None,
                    "club_name": None,
                    "scope": "simultaneous",
                }
            )
        if dates and max(dates) < date_from:
            break
        if not (response.get("pagination") or {}).get("has_next_page"):
            break
    return sessions


def _simultaneous_sessions(
    date_from: str,
    date_to: str,
) -> List[Dict[str, Any]]:
    series = list(create.mlBridgeFFLib.LANCELOT_TO_MIGRATION.items())
    if not series:
        return []
    with ThreadPoolExecutor(max_workers=min(8, len(series))) as executor:
        parts = list(
            executor.map(
                lambda item: _series_sessions(item[0], item[1], date_from, date_to),
                series,
            )
        )
    sessions: Dict[str, Dict[str, Any]] = {}
    for rows in parts:
        for row in rows:
            sessions[row["session_id"]] = row
    return list(sessions.values())


def _http_status(exc: requests.RequestException) -> Optional[int]:
    return exc.response.status_code if exc.response is not None else None


def _club_sessions(
    clubs: List[Dict[str, Any]],
    errors: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    sessions: Dict[str, Dict[str, Any]] = {}
    no_answer = 0
    for club in clubs:
        path = f"competitions/groups/{club['group_id']}/groupSessions"
        try:
            rows = create.mlBridgeFFLib.lancelot_get(
                path,
                params={"context[]": "result_status"},
            )
        except requests.RequestException as exc:
            # Lancelot occasionally fails while expanding result_status for an
            # otherwise valid group. The unexpanded endpoint still provides
            # the session list; personal-ranking lookup filters unpublished
            # sessions later.
            if (_http_status(exc) or 0) < 500:
                no_answer += _http_status(exc) is None
                if errors is None or no_answer > 1:
                    raise  # a second club without an answer is not that club's fault, and every further one could wait as long
                errors.append(
                    {
                        "error": "upstream_group_sessions_error",
                        "club_code": club.get("club_code"),
                        "club_name": club.get("club_name"),
                        "group_id": club.get("group_id"),
                        "http_status": _http_status(exc),
                        "detail": str(exc),
                    }
                )
                continue
            try:
                rows = create.mlBridgeFFLib.lancelot_get(path)
            except requests.RequestException as retry_exc:
                if errors is None:
                    raise
                errors.append(
                    {
                        "error": "upstream_group_sessions_error",
                        "club_code": club.get("club_code"),
                        "club_name": club.get("club_name"),
                        "group_id": club.get("group_id"),
                        "http_status": _http_status(retry_exc),
                        "detail": str(retry_exc),
                    }
                )
                continue
        for row in rows:
            session = row.get("session") or {}
            if session.get("hasResult") is False:
                continue
            session_id = session.get("id")
            session_date = _date(row.get("date"))
            if session_id is None or session_date is None:
                continue
            sessions[str(session_id)] = {
                "session_id": str(session_id),
                "date": session_date,
                "raw_date": row.get("date"),
                "session_label": session.get("label") or "",
                "moment": row.get("moment"),
                "series_id": (
                    (session.get("simultaneous") or {}).get("migrationId")
                ),
                "lancelot_series_id": (
                    (session.get("simultaneous") or {}).get("id")
                ),
                "group_id": club["group_id"],
                "club_code": club["club_code"],
                "club_name": club["club_name"],
                "scope": "specified_club",
            }
    return list(sessions.values())


def _indexed_baseline(resolved: create.ResolvedPlayer) -> Dict[str, Any]:
    rows = create.fetch_other_player_source_sessions(resolved.lancelot_id)
    if not rows:
        raise FileNotFoundError(
            f"No simultaneous-session index entries for player {resolved.requested_id!r}"
        )
    return rows[0]


def _known_clubs(clubs: List[str], errors: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The groups of the clubs that FFBridge knows; ``errors`` names the others."""
    _club_catalog()  # an error here is about FFBridge, not about one club
    groups: Dict[str, Dict[str, Any]] = {}
    for club in clubs:
        try:
            groups.update((row["group_id"], row) for row in resolve_clubs([club]))
        except (ValueError, requests.HTTPError) as exc:
            create._log(f"FFBridge club {club}: {exc!r}")
            errors.append(
                {"error": "club_not_found", "club_code": club, "club_name": None, "group_id": None, "detail": str(exc)}
            )
    return list(groups.values())


def _candidate_sessions(
    resolved: create.ResolvedPlayer,
    *,
    target_date: Optional[str],
    clubs: Optional[List[str]],
    club_errors: Optional[List[Dict[str, Any]]] = None,
    skip_unknown_clubs: bool = False,
) -> List[Dict[str, Any]]:
    today = date.today().isoformat()
    club_rows = _known_clubs(clubs, club_errors) if clubs and skip_unknown_clubs else resolve_clubs(clubs)
    club_sessions = (
        _club_sessions(club_rows, errors=club_errors) if club_rows else []
    )
    if target_date is not None:
        date.fromisoformat(target_date)
        date_from = target_date
        date_to = target_date
        baseline = None
    else:
        try:
            baseline = _indexed_baseline(resolved)
        except FileNotFoundError:
            if not club_sessions:
                raise
            baseline = None
        if baseline is not None:
            date_from = str(baseline["date"])
        else:
            current = date.today()
            season_year = current.year if current.month >= 7 else current.year - 1
            date_from = f"{season_year}-07-01"
        date_to = today
    candidates = _simultaneous_sessions(date_from, date_to)
    if baseline is not None and not any(
        row["session_id"] == str(baseline["session_id"]) for row in candidates
    ):
        candidates.append(
            {
                **baseline,
                "session_id": str(baseline["session_id"]),
                "scope": "simultaneous_index",
            }
        )
    if club_sessions:
        candidates.extend(
            row
            for row in club_sessions
            if date_from <= row["date"] <= date_to
        )
    deduplicated = {row["session_id"]: row for row in candidates}
    return sorted(
        deduplicated.values(),
        key=lambda row: (row["date"], row["session_id"]),
        reverse=True,
    )


def _personal_ranking(session_id: str, license_number: str) -> Optional[Dict[str, Any]]:
    try:
        return create.mlBridgeFFLib.lancelot_get(
            f"results/sessions/{session_id}/ranking/{license_number}"
        )
    except requests.HTTPError as exc:
        if exc.response is not None and exc.response.status_code == 404:
            return None
        raise


def _was_absent(candidate: Dict[str, Any], license_number: str) -> bool:
    with _absent_lock:
        return _absent.get((candidate["session_id"], license_number), 0.0) > time.monotonic()


def _remember_absent(candidate: Dict[str, Any], license_number: str) -> None:
    """Not for today's and yesterday's games: FFBridge may be publishing them just now."""
    if candidate["date"] >= (date.today() - timedelta(days=1)).isoformat():
        return
    with _absent_lock:
        if len(_absent) >= 50_000:
            _absent.clear()
        _absent[(candidate["session_id"], license_number)] = time.monotonic() + _ABSENT_TTL_S


def _pair(row: Dict[str, Any]) -> places.Pair:
    """A row of FFBridge's ranking as ffbridge_places reads it."""
    score = row.get("sessionScore")
    direction = row.get("orientation") or (row.get("team") or {}).get("orientation")
    return places.Pair(None if score is None else float(score), row.get("rank"), direction or None)


def _session_club_context(session_id: str, club_code: str) -> Dict[str, Any]:
    session = create.mlBridgeFFLib.lancelot_get(
        f"competitions/sessions/{session_id}",
        params={"context[]": ["result_status", "result_data"]},
    )
    scoring = {"scoring": session.get("rankingScoringType")}
    for group_session in session.get("groupSessions") or []:
        group = group_session.get("group") or {}
        organization = (
            (((group.get("phase") or {}).get("stade") or {}).get("organization"))
            or {}
        )
        if str(organization.get("ffbCode") or "") != club_code:
            continue
        return {
            **scoring,
            "group_id": (
                str(group["id"]) if group.get("id") is not None else None
            ),
            "club_name": (
                organization.get("name") or organization.get("label")
            ),
            "raw_date": group_session.get("date"),
            "moment": group_session.get("moment"),
        }
    return scoring


def _game(
    candidate: Dict[str, Any],
    ranking: Dict[str, Any],
    resolved: create.ResolvedPlayer,
) -> Dict[str, Any]:
    all_rows = create.mlBridgeFFLib.get_session_ranking(int(candidate["session_id"]))
    team = ranking.get("team") or {}
    own_row = next(
        (row for row in all_rows if str((row.get("team") or {}).get("id")) == str(team.get("id"))), None
    )
    # A national game names the club of each pair. A game of one club names none, in any row.
    simultaneous_id = str((own_row or ranking).get("simultaneousId") or "")
    local_rows = [
        row for row in all_rows if str(row.get("simultaneousId") or "") == simultaneous_id
    ]
    own, pairs = _pair(own_row or ranking), [_pair(row) for row in all_rows]
    # FFBridge gives every pair the first place until it has the scores.
    published = not create.ranking_unpublished(all_rows)
    ranked = published and own_row is not None
    two_lists = ranked and places.by_direction(pairs)
    list_size = places.list_size(own, pairs) if ranked else None
    club_code = simultaneous_id or str(candidate.get("club_code") or "")
    candidate = {
        **candidate,
        **_session_club_context(candidate["session_id"], club_code),
    }
    players = [_lineup_person(team.get(f"player{number}")) for number in (1, 2)]
    target_index = next(
        (index for index, person in enumerate(players) if _player_matches(person, resolved)),
        None,
    )
    if target_index is None:
        raise ValueError(
            f"Personal ranking did not contain player {resolved.requested_id!r}"
        )
    target = players[target_index]
    partner = players[1 - target_index]
    seats = {"NS": ("North", "South"), "EW": ("East", "West")}.get(own.direction or "", (None, None))
    if len(pairs) > 1 and len({pair.direction for pair in pairs}) == 1:  # the same for every pair: it says nothing
        seats = (None, None)
    in_imps = candidate.get("scoring") == "imp"
    raw_date = str(candidate.get("raw_date") or "")
    moment = _MOMENTS.get(str(candidate.get("moment") or "").upper())
    if moment is None and "T" in raw_date:
        try:
            hour = int(raw_date[11:13])
            moment = (
                "Après-midi" if hour >= 12 else "Matin" if hour > 0 else None
            )
        except ValueError:
            moment = None
    game = {
        "session_id": candidate["session_id"],
        "group_id": candidate.get("group_id"),
        "series_id": candidate.get("series_id"),
        "competition": candidate.get("session_label") or "FFBridge",
        "date": candidate["date"],
        "moment": moment,
        "club_code": club_code or None,
        "club_name": candidate.get("club_name"),
        # FFBridge's place in its list of the pair's direction, if the game has such lists.
        "direction": own.direction if two_lists else None,
        "direction_rank": own.rank if two_lists else None,
        "direction_team_count": list_size if two_lists else None,
        # The place among all pairs of the club. With two lists FFBridge has none, so it is counted here.
        "team_count": len(local_rows),
        "local_rank": places.overall(own, map(_pair, local_rows), two_lists) if ranked else None,
        # FFBridge's own place, and how many pairs are in the list that it belongs to.
        "general_rank": ranking.get("rank") if published else None,
        "general_team_count": list_size,
        "theoretical_rank": ranking.get("theoreticalRank"),
        "section": ranking.get("section") or team.get("section"),
        "table_number": ranking.get("tableNumber") or team.get("startTableNumber"),
        "team_id": team.get("id"),
        "player_name": _person_name(target),
        "player_seat": seats[target_index],
        "partner_name": _person_name(partner),
        "partner_seat": seats[1 - target_index],
        "percentage": None if in_imps else ranking.get("sessionScore"),
        "imps": ranking.get("sessionScore") if in_imps else None,
        "scope": candidate.get("scope"),
        "results_url": (
            f"https://www.ffbridge.fr/competitions/results/groups/"
            f"{candidate['group_id']}/sessions/{candidate['session_id']}/pairs/"
            f"{team.get('id')}"
            if candidate.get("group_id") and team.get("id")
            else None
        ),
    }
    game["summary"] = format_game_summary(game)
    return game


def _place(rank: int, pairs: int) -> str:
    return f"{_ordinal(rank)} of {pairs}"


def _named(*parts: tuple[str, Any]) -> str:
    """For example 'G. 16, TH. 90'; a part without a value is left out."""
    return ", ".join(f"{name} {value}" for name, value in parts if value is not None)


def format_game_summary(game: Dict[str, Any]) -> str:
    """The game in one line. What FFBridge doesn't tell (yet) is left out."""
    day, month, year = game["date"].split("-")[::-1]
    teams = f"{game['team_count']} équipes" if game["team_count"] else None
    finish = game["player_name"]
    overall = (game["local_rank"], game["team_count"])
    in_direction = (game["direction_rank"], game["direction_team_count"])
    if game["direction_rank"] is not None:
        side = "North-South" if game["direction"] == "NS" else "East-West"
        finish += f" finished {_place(*in_direction)} {side}, {_place(*overall)} overall"
    elif game["local_rank"] is not None:
        finish += f" finished {_place(*overall)}"
    # FFBridge's place is told apart only if it belongs to another list, as in a national game.
    general = (game["general_rank"], game["general_team_count"])
    ranks = _named(
        ("G.", None if general in (in_direction, overall) else game["general_rank"]), ("TH.", game["theoretical_rank"])
    )
    if ranks:
        finish += f" ({ranks})"
    section_table = _named(("Série", game["section"]), ("table", game["table_number"]))
    score, unit = (game["percentage"], "%") if game["imps"] is None else (game["imps"], "IMP")
    if game["player_seat"] is None:
        partnership = f"partner {game['partner_name']}" if game["partner_name"] else None
    else:
        partnership = (
            f"{game['player_name']} {game['player_seat']}, "
            f"{game['partner_name']} {game['partner_seat']}"
        )
    parts = [
        game["competition"],
        f"{day}/{month}/{year}",
        game.get("moment"),
        teams,
        finish,
        section_table,
        partnership,
        f"{_percentage(score)} {unit}" if score is not None else None,
        game.get("no_report"),
    ]
    return " — ".join(str(part) for part in parts[:2]) + " — " + " · ".join(
        str(part) for part in parts[2:] if part
    )


def _game_without_details(
    candidate: Dict[str, Any],
    ranking: Dict[str, Any],
    resolved: create.ResolvedPlayer,
    display_name: Optional[str],
) -> Dict[str, Any]:
    """The entry of a game that the player played but whose details can't be read."""
    team = ranking.get("team") or {}
    players = [_lineup_person(team.get(f"player{number}")) for number in (1, 2)]
    name = next((_person_name(person) for person in players if _player_matches(person, resolved)), None)
    return _game_from_index_row(
        {**candidate, "team_id": team.get("id")},
        name or display_name or str(resolved.requested_id),
    )


def _game_error(candidate: Dict[str, Any], error: str, exc: Exception) -> Dict[str, Any]:
    create._log(f"FFBridge session {candidate['session_id']}: {error}: {exc!r}")
    return {
        "error": error,
        "session_id": candidate["session_id"],
        "date": candidate["date"],
        "detail": str(exc),
    }


def _lookup(
    player: str,
    *,
    target_date: Optional[str],
    clubs: Optional[List[str]],
    first_only: bool,
    resolved: Optional[create.ResolvedPlayer] = None,
    display_name: Optional[str] = None,
    skip_unknown_clubs: bool = False,
    listed: Container[str] = (),
) -> Dict[str, Any]:
    """The player's games, newest first; only the newest with ``first_only``.

    One game that can't be read never hides the others: it is listed without its
    details, or left out if FFBridge can't even tell whether the player played it.
    ``game_errors`` names it in both cases, and ``coverage_complete`` is False.
    A club that can't be found is an error, as the caller named it; with
    ``skip_unknown_clubs`` it is left out and named in ``club_errors``.
    FFBridge isn't asked about the sessions in ``listed``, which the caller has already.
    """
    query = str(player or "").strip()
    if not query:
        raise ValueError("player is required; provide a player name or number")
    if resolved is None:
        auth = create.ensure_lancelot_auth()
        resolved, display_name = create.resolve_player_query(query, auth=auth)
    else:
        create.ensure_lancelot_auth()
    if not resolved.license_number:
        raise ValueError(f"Could not determine a license number for {query!r}")
    games: List[Dict[str, Any]] = []
    club_errors: List[Dict[str, Any]] = []
    game_errors: List[Dict[str, Any]] = []
    unknown: List[Exception] = []
    for candidate in _candidate_sessions(
        resolved,
        target_date=target_date,
        clubs=clubs,
        club_errors=club_errors,
        skip_unknown_clubs=skip_unknown_clubs,
    ):
        if candidate["session_id"] in listed or _was_absent(candidate, resolved.license_number):
            continue
        try:
            ranking = _personal_ranking(
                candidate["session_id"],
                resolved.license_number,
            )
        except (requests.HTTPError, ValueError) as exc:  # ValueError: the answer is not JSON
            if len(unknown) >= MAX_UNREADABLE_GAMES:
                raise
            unknown.append(exc)
            game_errors.append(_game_error(candidate, "upstream_ranking_error", exc))
            continue
        if not ranking:
            _remember_absent(candidate, resolved.license_number)
            continue
        try:
            games.append(_game(candidate, ranking, resolved))
        except (requests.ConnectionError, requests.Timeout):
            raise  # not this game's fault, and every further game could wait as long
        except Exception as exc:
            game_errors.append(_game_error(candidate, "game_details_error", exc))
            games.append(_game_without_details(candidate, ranking, resolved, display_name))
        if first_only:
            break
    if unknown and not games and not listed:
        raise unknown[0]
    return {
        "player_query": query,
        "player_id": resolved.lancelot_id,
        "player_license_number": resolved.license_number,
        "player_name": games[0]["player_name"] if games else display_name,
        "found": bool(games),
        "game": games[0] if games else None,
        "games": games,
        "summary": games[0]["summary"] if games else None,
        "coverage": (
            "configured simultaneous series plus specified current-season clubs"
            if clubs
            else "configured simultaneous series"
        ),
        "coverage_complete": not club_errors and not game_errors,
        "clubs": clubs or [],
        "club_errors": club_errors,
        "game_errors": game_errors,
    }


def _game_from_index_row(row: Dict[str, Any], display_name: str) -> Dict[str, Any]:
    competition = row.get("session_label") or row.get("competition_label") or "FFBridge"
    club = row.get("club") or row.get("club_name") or ""
    day = str(row.get("date") or "")[:10]
    game = {
        "session_id": str(row["session_id"]),
        "group_id": row.get("group_id"),
        "series_id": row.get("series_id"),
        "competition": competition,
        "date": day,
        "moment": None,
        "club_code": row.get("organization_id") or row.get("club_id") or row.get("club_code"),
        "club_name": club,
        "direction": None,
        "direction_rank": None,
        "direction_team_count": None,
        "team_count": None,
        "local_rank": None,
        "general_rank": None,
        "general_team_count": None,
        "theoretical_rank": None,
        "section": None,
        "table_number": None,
        "team_id": row.get("team_id"),
        "player_name": display_name,
        "player_seat": None,
        "partner_name": None,
        "partner_seat": None,
        "percentage": None,
        "imps": None,
        "scope": row.get("scope") or "simultaneous_index",
        "results_url": None,
    }
    game["summary"] = " — ".join(part for part in (competition, day, club) if part)
    return game


def last_game(player: str, clubs: Optional[List[str]] = None) -> Dict[str, Any]:
    query = str(player or "").strip()
    if not query:
        raise ValueError("player is required; provide a player name or number")
    if not clubs:
        indexed = create.resolve_player_from_index_query(query)
        if indexed is not None:
            resolved, display_name = indexed
            try:
                baseline = _indexed_baseline(resolved)
            except FileNotFoundError:
                baseline = None
            latest_date = str((baseline or {}).get("date") or "")[:10]
            if baseline is not None and latest_date >= date.today().isoformat():
                game = _game_from_index_row(
                    baseline, display_name or str(resolved.requested_id)
                )
                return {
                    "player_query": query,
                    "player_id": resolved.lancelot_id,
                    "player_license_number": resolved.license_number,
                    "player_name": game["player_name"],
                    "found": True,
                    "game": game,
                    "games": [game],
                    "summary": game["summary"],
                    "coverage": "indexed simultaneous sessions",
                    "coverage_complete": True,
                    "clubs": [],
                    "club_errors": [],
                    "game_errors": [],
                }
            return _lookup(
                query,
                target_date=None,
                clubs=None,
                first_only=True,
                resolved=resolved,
                display_name=display_name,
            )
    return _lookup(query, target_date=None, clubs=clubs, first_only=True)


def played_today(player: str, clubs: Optional[List[str]] = None) -> Dict[str, Any]:
    result = _lookup(
        player,
        target_date=date.today().isoformat(),
        clubs=clubs,
        first_only=False,
    )
    result["played"] = result["found"]
    result["date"] = date.today().isoformat()
    return result
