# streamlit program to display French Bridge (ffbridge) game results and statistics.
# Invoke from system prompt using: streamlit run ffbridge_streamlit.py

# todo (priority):

# todo:
# before production, ask claude to check for bugs and concurrency issues.
# move any Roy Rene code into mlBridgeBPLib
# get lancelot api working again modeling on ffbridge (legacy?) api.
# show df of freq of scores; freq, score, matchpoints
# implement ffbridge_auth_playwright.py code to get bearer token. use it if .env doesn't exist or hatch a scheme to refresh token.(?)
# tell ffbridge to unblock my ip address
# Refactor common postmortem methods into ml bridge class. Sync with other postmortem projects.
# Decide on whether to use faster RRN code or slower be-nice-to-server code? Does it matter?
# Some tournament result pages (Monday Simultané Octopus) omit Contract e.g. 34350. lancelot api doesn't know of the event.


import streamlit as st
import streamlit_chat
from streamlit_extras.bottom_container import bottom
from stqdm import stqdm
# from streamlit_autocomplete.autocomplete import st_textcomplete_autocomplete  # Not working as expected


import pathlib
import re
import pandas as pd # only used for __version__ for now. might need for plotting later as pandas plotting support is better than polars.
import polars as pl
import requests
import duckdb
import json
import sys
import os
import asyncio
from datetime import datetime, timedelta, timezone
from dotenv import load_dotenv

from urllib.parse import urlparse
from typing import Dict, Any, List, Mapping, Optional, Union, Tuple, Callable
from typing_extensions import TypedDict

import endplay # for __version__

# ----------------------------
# Debug helpers (persist across reruns)
# ----------------------------

def _debug_init_state() -> None:
    if '_debug_items' not in st.session_state:
        st.session_state._debug_items = []
    if '_debug_max_items' not in st.session_state:
        st.session_state._debug_max_items = 50


def debug_capture_df(label: str, df: Any, source: Optional[str] = None) -> None:
    """Capture a dataframe for later viewing in the Debug expander."""
    if not st.session_state.get('debug_mode', False):
        return
    _debug_init_state()
    try:
        shape = getattr(df, "shape", None)
    except Exception:
        shape = None
    st.session_state._debug_items.append({
        "type": "df",
        "label": label,
        "source": source,
        "shape": shape,
        "df": df,
        "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })
    # Trim
    if len(st.session_state._debug_items) > st.session_state._debug_max_items:
        st.session_state._debug_items = st.session_state._debug_items[-st.session_state._debug_max_items:]


def render_debug_expander() -> None:
    """Render a persistent debug UI section in the main page (survives reruns)."""
    if not st.session_state.get('debug_mode', False):
        return

    _debug_init_state()
    
    # Only show the debug expander if there's something to display
    has_player_row = 'player_row' in st.session_state and st.session_state.player_row is not None
    has_partner_row = 'partner_row' in st.session_state and st.session_state.partner_row is not None
    has_df = 'df' in st.session_state and st.session_state.df is not None
    has_debug_items = bool(st.session_state._debug_items)
    
    if not (has_player_row or has_partner_row or has_df or has_debug_items):
        return
    
    with st.expander("Debug", expanded=True):
        # Quick snapshots from session_state (if present)
        if has_player_row:
            st.caption("player_row (session_state)")
            st.dataframe(st.session_state.player_row, selection_mode='single-row')
        if has_partner_row:
            st.caption("partner_row (session_state)")
            st.dataframe(st.session_state.partner_row, selection_mode='single-row')
        if has_df:
            st.caption(f"df (session_state) shape: {getattr(st.session_state.df, 'shape', None)}")

        # Captured debug items (all API accesses are shown as dfs) in chronological order
        if has_debug_items:
            if has_player_row or has_partner_row or has_df:
                st.markdown("---")
            for item in st.session_state._debug_items[-20:]:
                if item.get("type") == "df":
                    src = f" | {item['source']}" if item.get("source") else ""
                    st.caption(f"{item.get('ts','')} | {item.get('label','')} shape: {item.get('shape')}{src}")
                    st.dataframe(item.get("df"), selection_mode='single-row')

# Only declared to display version information
#import fastai
import numpy as np
import pandas as pd
#import safetensors
#import sklearn
#import torch

_APP_DIR = pathlib.Path(__file__).resolve().parent
# Docker: /app/<app>; monorepo: src/<app> or src/ffbridge/<app>
_REQUIRED_LIBS = ('mlBridge', 'streamlitlib')

def _is_lib_dir(p: pathlib.Path) -> bool:
    # Reject empty leftover dirs after git removes vendored junction copies
    # (__pycache__ alone still makes Path.is_dir() true).
    return p.is_dir() and (p / '__init__.py').is_file()

_resolved_libs = []
for _name in _REQUIRED_LIBS:
    _candidates = (
        _APP_DIR / _name,
        _APP_DIR.parent / _name,
        _APP_DIR.parent.parent / _name,
    )
    _found = next((p for p in _candidates if _is_lib_dir(p)), None)
    if _found is None:
        raise FileNotFoundError(
            f"{_name} not found at " + " or ".join(str(p) for p in _candidates)
        )
    _resolved_libs.append(_found)
_path_roots = {_APP_DIR, *(_p.parent for _p in _resolved_libs)}
for _p in _path_roots:
    _s = str(_p)
    if _s not in sys.path:
        sys.path.append(_s)
for _p in _resolved_libs:
    _s = str(_p)
    if _p.name == 'mlBridge':
        if _s not in sys.path:
            sys.path.append(_s)  # logging_config and friends
    else:
        if _s in sys.path:
            sys.path.remove(_s)
        sys.path.insert(0, _s)

import mlBridge.mlBridgeLib as mlBridgeLib
import mlBridge.mlBridgeFFLib as mlBridgeFFLib
from mlBridge import mlBridgeBPLib
import streamlitlib
import time
#import mlBridgeLib
from mlBridge.mlBridgeAugmentLib import (
    AllAugmentations,
)
from mlBridge.mlBridgeScoreSourceReport import columns_to_read, render_score_source_section
from mlBridge.mlBridgeShadowLib import render_replay_section
from mlBridge.mlBridgeApiCommon import DEFAULT_SQL_MEMORY_LIMIT, _time_limit as sql_time_limit, lock_down_duckdb
from mlBridge.mlBridgePostmortemLib import (
    VISITOR_SQL_KEY,
    PostmortemBase,
    attach_hand_expectations,
    cast_numeric_display_columns,
    chrome_text,
    language_from_accept_language,
    localized_field,
    query_reads_own_table,
    report_language,
    show_visitor_answer,
    sidebar_ai_auctions_link,
    when_connection_free,
)
#import mlBridgeEndplayLib
import ffbridge_both_ways as both_ways
import ffbridge_deal_check as deal_check
import ffbridge_postmortem_create as pm_create
import ffbridge_postmortem_api_client as pm_api

# Type definitions for better type checking
class ApiUrlConfig(TypedDict):
    url: str
    should_cache: bool

class ApiUrlsDict(TypedDict):
    simultaneous_deals: ApiUrlConfig
    simultaneous_description_by_organization_id: ApiUrlConfig
    simultaneous_tournaments_by_organization_id: ApiUrlConfig
    my_infos: ApiUrlConfig
    members: ApiUrlConfig
    person: ApiUrlConfig
    organization_by_person_organization_id: ApiUrlConfig
    person_by_person_organization_id: ApiUrlConfig

class DataFramesDict(TypedDict):
    boards: Optional[pl.DataFrame]
    score_frequency: Optional[pl.DataFrame]


def _derive_person_organization_id_scalar(members_df: pl.DataFrame) -> Optional[int]:
    """Derive a single person_organization_id from members DataFrame.
    Preference order:
    1) st.session_state.org_id if present in seasons_organization_id
    2) last value of unique(non-null) seasons_organization_id
    3) None
    """
    try:
        if members_df is None or 'seasons_organization_id' not in members_df.columns:
            return None
        person_org_series = members_df['seasons_organization_id'].drop_nulls().unique()
        candidate_ids = person_org_series.to_list() if hasattr(person_org_series, 'to_list') else list(person_org_series)
        org_id = st.session_state.get('org_id')
        if org_id in candidate_ids:
            return int(org_id)
        if len(candidate_ids):
            return int(candidate_ids[-1])
    except Exception:
        pass
    return None

def make_api_request_licencie(full_url: str, headers: Optional[Dict[str, str]] = None) -> Optional[Dict[str, Any]]:
    """Classic api.ffbridge.fr client. Disabled: that API is deprecated."""
    raise RuntimeError(
        "The FFBridge Classic API (api.ffbridge.fr) is deprecated. "
        "This app uses Lancelot only."
    )

# The FFBridge Classic API is deprecated. This app talks only to Lancelot.
# URL builders and the low-level Lancelot client live in mlBridgeFFLib.
lancelot_api_url = mlBridgeFFLib.lancelot_api_url

API_SOURCE_LANCELOT = 'lancelot'


def auto_detect_api_source() -> str:
    """Lancelot is the only supported FFBridge API."""
    return API_SOURCE_LANCELOT


def get_api_source() -> str:
    """Ignore any stored or bookmarked Classic selection."""
    return API_SOURCE_LANCELOT


def is_lancelot_mode() -> bool:
    return True


def get_lancelot_token() -> str:
    """Return the session's Lancelot bearer token, failing fast if there is none."""
    token = st.session_state.get('ffbridge_bearer_token')
    if not token:
        raise ValueError("No Lancelot bearer token available. Set FFBRIDGE_EMAIL/FFBRIDGE_PASSWORD or FFBRIDGE_BEARER_TOKEN_LANCELOT in .env.")
    return token


def _sync_lancelot_session_token(token: str) -> None:
    st.session_state.ffbridge_bearer_token = token
    st.session_state.lancelot_token_valid = True


def _validated_lancelot_token(*, force: bool = False) -> str:
    """Return a library-validated Lancelot token and keep session_state in sync.

    Streamlit can keep a stale FFBRIDGE_BEARER_TOKEN_LANCELOT in session_state
    after startup. ensure_lancelot_auth() re-checks persons/me and refreshes
    via Firebase when the env token is rejected.
    """
    auth = pm_create.ensure_lancelot_auth(force=force)
    _sync_lancelot_session_token(auth.token)
    return auth.token


def _is_lancelot_unauthorized(exc: BaseException) -> bool:
    response = getattr(exc, "response", None)
    return response is not None and response.status_code == 401


def make_lancelot_request(path: str, use_auth: bool = True) -> Any:
    """GET a Lancelot API path and return parsed JSON.

    Args:
        path: path portion (no leading slash), e.g. 'persons/search?name=x'
        use_auth: include the Lancelot bearer token (required for user/person endpoints)
    """
    token = get_lancelot_token() if use_auth else None
    print(f"Making Lancelot API request to: {lancelot_api_url(path)}")
    try:
        return mlBridgeFFLib.lancelot_get(path, token=token)
    except requests.exceptions.HTTPError as e:
        if use_auth and _is_lancelot_unauthorized(e):
            token = _validated_lancelot_token(force=True)
            return mlBridgeFFLib.lancelot_get(path, token=token)
        raise


_LANCELOT_SEARCH_SCHEMA = {
    'person_id': pl.Utf8,
    'person_firstname': pl.Utf8,
    'person_lastname': pl.Utf8,
    'person_license_number': pl.Utf8,
    'person_migration_id': pl.Int64,
}


def _lancelot_search_df(rows: List[Dict[str, Any]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=_LANCELOT_SEARCH_SCHEMA)


def _lancelot_search_row(
    *,
    person_id: str,
    license_number: str = '',
    firstname: str = '',
    lastname: str = '',
    migration_id: Any = None,
) -> Dict[str, Any]:
    mid = None
    if migration_id is not None and str(migration_id).strip().lstrip('-').isdigit():
        mid = int(migration_id)
    return {
        'person_id': str(person_id),
        'person_firstname': firstname or '',
        'person_lastname': lastname or '',
        'person_license_number': str(license_number or ''),
        'person_migration_id': mid,
    }


def _license_lookup_from_logged_in_user(query: str) -> Optional[pl.DataFrame]:
    """Resolve the signed-in player's own license/Lancelot/Classic id without Lancelot."""
    wanted = pm_create._norm_digits(query)
    lancelot_id = st.session_state.get('logged_in_lancelot_id')
    if not lancelot_id:
        return None
    aliases = {
        pm_create._norm_digits(value)
        for value in (
            st.session_state.get('logged_in_license_number'),
            lancelot_id,
            st.session_state.get('logged_in_player_id'),
        )
        if value
    }
    if wanted not in aliases:
        return None
    return _lancelot_search_df([
        _lancelot_search_row(
            person_id=str(lancelot_id),
            license_number=str(st.session_state.get('logged_in_license_number') or ''),
            migration_id=st.session_state.get('logged_in_player_id'),
        )
    ])


def _search_df_if_license_match(
    query: str,
    *,
    person_id: Optional[str],
    license_number: Optional[str],
    migration_id: Any = None,
) -> Optional[pl.DataFrame]:
    if not person_id or not license_number:
        return None
    if pm_create._norm_digits(license_number) != pm_create._norm_digits(query):
        return None
    return _lancelot_search_df([
        _lancelot_search_row(
            person_id=str(person_id),
            license_number=str(license_number),
            migration_id=migration_id,
        )
    ])


def _license_lookup_from_index_or_api(query: str) -> Optional[pl.DataFrame]:
    """Resolve a known license from the player-session index, then the writer API."""
    try:
        indexed = pm_create._resolve_player_from_index(f"license:{query}")
    except FileNotFoundError:
        indexed = None
    if indexed is not None:
        found = _search_df_if_license_match(
            query,
            person_id=indexed.lancelot_id,
            license_number=indexed.license_number,
            migration_id=indexed.classic_person_id,
        )
        if found is not None:
            return found
    try:
        resolved = pm_api.resolve_player(f"license:{query}")
    except pm_api.FfbridgeApiClientError as e:
        print(f"search_members: API resolve failed for {query!r}: {e}")
        return None
    return _search_df_if_license_match(
        query,
        person_id=resolved.get('player_id') or resolved.get('lancelot_id'),
        license_number=resolved.get('player_license_number') or resolved.get('license_number'),
        migration_id=resolved.get('classic_person_id'),
    )


def _search_persons_lancelot(query: str) -> List[Dict[str, Any]]:
    try:
        return mlBridgeFFLib.search_persons(query, _validated_lancelot_token())
    except requests.exceptions.HTTPError as e:
        if _is_lancelot_unauthorized(e):
            return mlBridgeFFLib.search_persons(query, _validated_lancelot_token(force=True))
        raise


def _fuzzy_search_persons_from_index(query: str, limit: int = 40) -> List[Dict[str, Any]]:
    """Elo-style name matches from the local Lancelot person index."""
    try:
        from mlBridge.mlBridgeFFIndexLib import load_persons
    except ImportError:
        return []
    try:
        persons = load_persons()
    except (FileNotFoundError, OSError, ValueError):
        return []
    if persons.is_empty() or "display_name" not in persons.columns:
        return []
    names = persons["display_name"].drop_nulls().unique().to_list()
    matched = [name for name in names if streamlitlib.name_query_matches(name, query)]
    if not matched:
        return []
    hits = persons.filter(pl.col("display_name").is_in(matched))
    rows = []
    for rec in hits.to_dicts():
        display = str(rec.get("display_name") or "").strip()
        parts = display.split()
        first = " ".join(parts[:-1]) if len(parts) > 1 else display
        last = parts[-1] if parts else ""
        rows.append(
            {
                "id": rec.get("lancelot_person_id"),
                "ffbId": rec.get("license_number"),
                "firstName": first,
                "lastName": last,
                "migrationId": rec.get("classic_person_id"),
                "player_name": display,
            }
        )
    ranked = streamlitlib.rank_named_records(rows, query, name_key="player_name")
    return ranked[:limit]


def search_members(query: str) -> pl.DataFrame:
    """Source-aware member search.

    Returns a normalized DataFrame with columns:
    person_id, person_firstname, person_lastname, person_license_number

    person_id is the Lancelot person id.
    Numeric lookups use the signed-in identity or the player-session
    index first so an expired bearer token does not block a known license.
    """
    q = (query or '').strip()
    if is_lancelot_mode():
        if q.isdigit():
            local = _license_lookup_from_logged_in_user(q)
            if local is not None:
                return local
            indexed = _license_lookup_from_index_or_api(q)
            if indexed is not None:
                return indexed
        items = list(_search_persons_lancelot(q))
        if not q.isdigit():
            seen = {str(item.get("id") or "") for item in items}
            for item in _fuzzy_search_persons_from_index(q):
                person_id = str(item.get("id") or "")
                if person_id and person_id not in seen:
                    seen.add(person_id)
                    items.append(item)
            named = []
            for item in items:
                first = item.get("firstName") or ""
                last = item.get("lastName") or ""
                named.append({**item, "player_name": f"{first} {last}".strip()})
            items = streamlitlib.rank_named_records(named, q, name_key="player_name")
        rows = [
            _lancelot_search_row(
                person_id=str(item['id']),
                license_number=str(item.get('ffbId') or ''),
                firstname=item.get('firstName') or '',
                lastname=item.get('lastName') or '',
                migration_id=item.get('migrationId'),
            )
            for item in items
            if item.get("id")
        ]
        return _lancelot_search_df(rows)
    raise RuntimeError(
        "The FFBridge Classic API is deprecated. Member search uses Lancelot only."
    )


# Legacy function - now handled by the base class
def ShowDataFrameTable(df: pl.DataFrame, key: str, query: str = 'SELECT * FROM self', show_sql_query: bool = True, height_rows: int = 25) -> Optional[pl.DataFrame]:
    """Legacy function - use app.ShowDataFrameTable instead"""
    if 'app' in st.session_state:
        return st.session_state.app.ShowDataFrameTable(df, key, query, show_sql_query, height_rows)
    else:
        # Fallback for backward compatibility
        if show_sql_query and st.session_state.show_sql_query:
            st.text(f"SQL Query: {query}")

        if 'from self' not in query.lower():
            query = 'FROM self ' + query
        
        try:
            con = get_session_duckdb_connection()
            result_df = when_connection_free(lambda: con.sql(query).pl())
            st.text(f"Result is a dataframe of {len(result_df)} rows.")
            streamlitlib.ShowDataFrameTable(result_df, key, height_rows=height_rows)
        except Exception as e:
            st.error(f"duckdb exception: error:{e} query:{query}")
            return None
        
        return result_df


# ----------------------------
# Sidebar <-> URL query-param sync
# ----------------------------
#
# Each entry maps a URL query-param name to the underlying st.session_state key
# that drives a sidebar widget, plus parser/serializer helpers.
#
# - parser:   str (from URL) -> typed value stored in session_state. Raise on bad input.
# - serializer: typed value -> str (for URL). Return None to omit the param from the URL.
#
# Add new sidebar options here to make them URL-syncable.

def _serialize_session_id(value: Any) -> Optional[str]:
    """Write session_id=latest when the open game is the most recent one."""
    if value is None:
        return None
    try:
        session_id = int(value)
    except (TypeError, ValueError):
        return str(value)
    latest = _latest_session_id(_player_game_urls())
    if latest is not None and latest == session_id:
        return "latest"
    return str(session_id)


def _parse_language_param(raw: str) -> str:
    value = str(raw).strip().lower()
    if value not in ("en", "fr"):
        raise ValueError(f"invalid language URL param value: {raw!r}")
    return value


def accept_language_header() -> Optional[str]:
    """Browser Accept-Language from the Streamlit request, when the runtime exposes it."""
    try:
        headers = st.context.headers
    except Exception:
        return None
    if not headers:
        return None
    return headers.get("Accept-Language") or headers.get("accept-language")


def ensure_report_language() -> None:
    """Use ?lang= when it is already in session. Otherwise follow the browser."""
    if st.session_state.get("report_language") in ("en", "fr"):
        return
    st.session_state.report_language = language_from_accept_language(accept_language_header())


def _language_option_label(code: str) -> str:
    return "Français" if code == "fr" else "English"


def show_morty_intro() -> None:
    for index, line in enumerate(morty_intro_lines(), start=1):
        streamlit_chat.message(
            line,
            key=f"intro_message_{index}",
            logo=st.session_state.assistant_logo,
        )


def morty_intro_lines() -> List[str]:
    return [
        chrome_text(
            "intro_1",
            "Hi. I'm Morty. Your friendly postmortem chatbot. I only want to chat about ffbridge pair matchpoint games using a Mitchell movement and not shuffled.",
        ),
        chrome_text(
            "intro_2",
            "I'm optimized for large screen devices such as a notebook or monitor. Do not use a smartphone.",
        ),
        chrome_text(
            "intro_3",
            "To start our postmortem chat, I'll need the a player number of your ffbridge game. It will be the subject of our chat.",
        ),
        chrome_text(
            "intro_4",
            "Enter the player number in the left sidebar or just re-enter the default player number. Press the enter key to begin.",
        ),
        chrome_text(
            "intro_5",
            "I'm just a Proof of Concept so don't double me.",
        ),
    ]


def _parse_bool_param(raw: str) -> bool:
    s = str(raw).strip().lower()
    if s in ('1', 'true', 't', 'yes', 'y', 'on'):
        return True
    if s in ('0', 'false', 'f', 'no', 'n', 'off'):
        return False
    raise ValueError(f"invalid boolean URL param value: {raw!r}")


SIDEBAR_URL_PARAM_MAP: Dict[str, Dict[str, Callable[[Any], Any]]] = {
    'player_id': {
        'state_key': 'player_id',
        'parser': lambda v: str(v),
        'serializer': lambda v: None if v is None else str(v),
    },
    'session_id': {
        'state_key': 'session_id',
        # 'latest' means the most recent game.
        'parser': lambda v: None if str(v).strip().lower() == 'latest' else int(v),
        'serializer': _serialize_session_id,
    },
    'single_dummy_sample_count': {
        'state_key': 'single_dummy_sample_count',
        'parser': lambda v: int(v),
        'serializer': lambda v: None if v is None else str(int(v)),
    },
    'show_sql_query': {
        'state_key': 'show_sql_query',
        'parser': _parse_bool_param,
        'serializer': lambda v: None if v is None else ('1' if bool(v) else '0'),
    },
    'debug_mode': {
        'state_key': 'debug_mode',
        'parser': _parse_bool_param,
        'serializer': lambda v: None if v is None else ('1' if bool(v) else '0'),
    },
    'lang': {
        'state_key': 'report_language',
        'parser': _parse_language_param,
        'serializer': lambda v: v if v in ('en', 'fr') else None,
    },
}


def apply_url_params_to_session_state() -> None:
    """Read URL query params and write them into st.session_state for registered sidebar options.

    Called once during session initialization (after defaults are set) so URL params
    take precedence over defaults. Unknown / unparseable params are skipped with a warning.
    """
    qp = st.query_params
    if 'api_source' in qp:
        del qp['api_source']
    for url_key, cfg in SIDEBAR_URL_PARAM_MAP.items():
        if url_key not in qp:
            continue
        raw = qp[url_key]
        try:
            value = cfg['parser'](raw)
        except Exception as e:
            print(f"Warning: ignoring URL param {url_key}={raw!r}: {e}")
            continue
        st.session_state[cfg['state_key']] = value


def sync_session_state_to_url_params() -> None:
    """Write registered sidebar options from st.session_state back to URL query params.

    Called near the end of every render so the URL always reflects current sidebar state.
    Idempotent: only writes when the serialized value differs from the current URL param.
    Values that serialize to None (e.g. None state) are removed from the URL.
    """
    qp = st.query_params
    for url_key, cfg in SIDEBAR_URL_PARAM_MAP.items():
        state_key = cfg['state_key']
        value = st.session_state.get(state_key, None)
        serialized = cfg['serializer'](value)
        current = qp.get(url_key)
        if serialized is None:
            if url_key in qp:
                del qp[url_key]
        else:
            if current != serialized:
                qp[url_key] = serialized


def game_url_on_change() -> None:
    """Handle game URL input change event"""
    st.session_state.game_url = st.session_state.create_sidebar_game_url_on_change
    st.session_state.sql_query_mode = False


def chat_input_on_submit() -> None:
    """Handle chat input submission and process SQL queries"""
    if 'app' in st.session_state:
        st.session_state.app.chat_input_on_submit()
    else:
        # Fallback for backward compatibility
        prompt = st.session_state.main_prompt_chat_input
        sql_query = process_prompt_macros(prompt)
        if not st.session_state.sql_query_mode:
            st.session_state.sql_query_mode = True
            st.session_state.sql_queries.clear()
        st.session_state.sql_queries.append((prompt,sql_query))
        st.session_state.main_section_container = st.empty()
        st.session_state.main_section_container = st.container()
        with st.session_state.main_section_container:
            for i, (prompt,sql_query) in enumerate(st.session_state.sql_queries):
                ShowDataFrameTable(st.session_state.df, query=sql_query, key=f'user_query_main_doit_{i}')


def single_dummy_sample_count_on_change() -> None:
    """Handle single dummy sample count input change event"""
    st.session_state.single_dummy_sample_count = st.session_state.single_dummy_sample_count_number_input
    if st.session_state.get("game_to_open") is None:  # otherwise create_sidebar opens that game
        change_game_state(st.session_state.player_id, st.session_state.session_id)
    st.session_state.sql_query_mode = False


def sql_query_on_change() -> None:
    """Handle SQL query input change event"""
    st.session_state.show_sql_query = st.session_state.show_sql_query_checkbox
    #st.session_state.sql_query_mode = False # don't alter sql query mode.


def debug_mode_on_change() -> None:
    """Handle debug mode input change event"""
    st.session_state.debug_mode = st.session_state.debug_mode_checkbox
    #st.session_state.sql_query_mode = False # don't alter sql query mode.


def generic_input_on_change() -> None:
    """Generic handler for input change events that disable SQL query mode"""
    st.session_state.sql_query_mode = False


def debug_player_id_names_change() -> None:
    # assign changed selectbox value (debug_player_id_names_selectbox). e.g. ['2663279','Robert Salita']
    player_id_name = st.session_state.debug_player_id_names_selectbox
    change_game_state(player_id_name[0], None)


# Legacy callback aliases - all delegate to generic handler
group_id_on_change = generic_input_on_change
session_id_on_change = generic_input_on_change  
team_id_on_change = generic_input_on_change
simultane_id_on_change = generic_input_on_change
teams_id_on_change = generic_input_on_change
org_id_on_change = generic_input_on_change
player_license_number_on_change = generic_input_on_change


def can_clear_cache() -> bool:
    """Only on a developer's own PC: all visitors, the API and the chatbot tools share the cache folder."""
    return 'development' in os.getenv('STREAMLIT_ENV', '').split(',')


def clear_cache() -> None:
    """Clear all cache files in the cache directory"""
    if not can_clear_cache():
        return
    cache_dir = pathlib.Path(st.session_state.cache_dir)
    if cache_dir.exists():
        cleared_count = 0
        for file in cache_dir.rglob('*'):
            if file.is_file():
                try:
                    file.unlink()
                    cleared_count += 1
                except Exception as e:
                    print(f"Error deleting {file}: {e}")
        st.success(f"Cleared {cleared_count} cache files from {cache_dir}")
    else:
        st.info("Cache directory does not exist")


def _service_player(player_id: Any) -> str:
    """How to name the page's player to the service, which refuses a number of two people.

    The page's ``player_id`` is a license, or the Lancelot id of a player without one.
    An address or a search may also hold a number with its kind (``lancelot:246273``).
    """
    if ":" in str(player_id):
        return str(player_id)
    is_lancelot_id = str(player_id) == str(st.session_state.get("lancelot_player_id"))
    return f"{'lancelot' if is_lancelot_id else 'license'}:{player_id}"


def filter_dataframe(df: pl.DataFrame) -> pl.DataFrame:
    """Filter DataFrame to show boards played by specific player and partner
    
    Args:
        df: Input DataFrame containing board data
        
    Returns:
        Filtered DataFrame with additional boolean columns for board filtering
    """

    # Player_ID_* / lineup_* / Declarer_ID store Lancelot ids only. The player's
    # other numbers can be another player's Lancelot id. The partner's seat of a
    # Bridge+ game stores a license; partner_id is what the seat stores.
    player_id = str(st.session_state.get("lancelot_player_id") or st.session_state.player_id)
    partner_id = str(st.session_state.get("partner_id"))
    full_directions_d = {'N':'north', 'E':'east', 'S':'south', 'W':'west'}
    if f"lineup_{full_directions_d[st.session_state.player_direction]}Player_id" in df.columns:
        lineup_col = f'lineup_{full_directions_d[st.session_state.player_direction]}Player_id'
        df = df.with_columns(
        pl.col(lineup_col).cast(pl.Utf8).eq(player_id).alias('Boards_I_Played'),
        pl.col('Declarer_ID').cast(pl.Utf8).eq(player_id).alias('Boards_I_Declared'),
        pl.col('Declarer_ID').cast(pl.Utf8).eq(partner_id).alias('Boards_Partner_Declared'),
    )
    elif "Pair_Direction" in df.columns:
        # todo: better way to determine Boards_I_Played than above?
        df = df.with_columns(
            pl.col(f'Player_ID_{st.session_state.player_direction}').cast(pl.Utf8).eq(player_id).alias('Boards_I_Played'),
        )
        df = df.with_columns(
            pl.col('Boards_I_Played').and_(pl.col('Declarer_Direction').eq(st.session_state.player_direction)).alias('Boards_I_Declared'),
            pl.col('Boards_I_Played').and_(pl.col('Declarer_Direction').eq(st.session_state.partner_direction)).alias('Boards_Partner_Declared'),
        )
    else:
        st.error(f"Unable to match pair to boards.")
    df = df.with_columns(
        pl.col('Boards_I_Played').alias('Boards_We_Played'),
        pl.col('Boards_I_Played').alias('Our_Boards'),
        (pl.col('Boards_I_Declared') | pl.col('Boards_Partner_Declared')).alias('Boards_We_Declared'),
    )
    df = df.with_columns(
        (pl.col('Boards_I_Played') & ~pl.col('Boards_We_Declared') & pl.col('Contract').ne('PASS')).alias('Boards_Opponent_Declared'),
    )

    return df


def extract_group_id_session_id_team_id() -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Extract group ID, session ID, and team ID from session state
    
    Returns:
        Tuple of (group_id, session_id, team_id) - all may be None
    """
    parsed_url = urlparse(st.session_state.game_url)
    #print(f"parsed_url:{parsed_url}")
    path_parts = parsed_url.path.split('/')
    #print(f"path_parts:{path_parts}")

    # Find indices by keywords instead of fixed positions
    if 'groups' in path_parts:
        group_index = path_parts.index('groups') + 1
    else:
        st.error(f"Invalid or missing group in URL: {st.session_state.game_url}")
        return True
    if 'sessions' in path_parts:
        session_index = path_parts.index('sessions') + 1
    else:
        st.error(f"Invalid or missing session in URL: {st.session_state.game_url}")
        return True
    if 'pairs' in path_parts:
        pair_index = path_parts.index('pairs') + 1
    else:
        st.error(f"Invalid or missing pair in URL: {st.session_state.game_url}")
        return True
    #print(f"group_index:{group_index} session_index:{session_index} pair_index:{pair_index}")
    
    extracted_group_id = int(path_parts[group_index])
    extracted_session_id = int(path_parts[session_index])
    extracted_team_id = int(path_parts[pair_index])
    st.session_state.group_id = extracted_group_id
    st.session_state.session_id = extracted_session_id
    st.session_state.team_id = extracted_team_id
    #print(f"extracted_group_id:{extracted_group_id} extracted_session_id:{extracted_session_id} extracted_team_id:{extracted_team_id}")
    return False

from typing import Dict, Any, List
from urllib.parse import urlparse

def create_directory_structure(path: pathlib.Path) -> None:
    """Create directory structure if it doesn't exist"""
    pathlib.Path(path).mkdir(parents=True, exist_ok=True)

def get_path_from_url(url: str) -> pathlib.Path:
    """Extract path from URL and convert to Path object"""
    parsed_url = urlparse(url)
    path = pathlib.Path(parsed_url.path.lstrip('/'))
    return path

def fetch_json(url: str) -> List[Dict[str, Any]]:
    """Fetch JSON data from the specified URL"""
    try:
        headers = {
            "Authorization": f"Bearer {st.session_state.ffbridge_bearer_token}",
            "accept": "application/json, text/plain, */*",
            "accept-language": "en-US,en;q=0.9,fr;q=0.8",
            "origin": "https://www.ffbridge.fr",
            "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        }
        response = requests.get(url, headers=headers)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"Error fetching data: {e}")
        raise
    except json.JSONDecodeError as e:
        print(f"Error parsing JSON: {e}")
        raise


def save_json(data: List[Dict[str, Any]], file_path: pathlib.Path) -> None:
    """Save JSON data to the specified file path"""
    try:
        create_directory_structure(file_path.parent)
        json_file = file_path.with_suffix('.json')
        json_file.write_text(json.dumps(data, indent=2), encoding='utf-8')
        #print(f"\nJSON has been saved to {json_file}")
    except IOError as e:
        print(f"Error saving file: {e}")
        raise


def create_dataframe(data: List[Dict[str, Any]]) -> pl.DataFrame:
    """Create a Polars DataFrame from the JSON data"""
    try:
        # Convert list of dictionaries directly to DataFrame
        df = pl.DataFrame(data)
        return df
    except Exception as e:
        print(f"Error creating DataFrame: {e}")
        raise


def _df_from_json_normalize(json_data: Any, sep: str = '_') -> pl.DataFrame:
    """Normalize JSON with pandas, then build a Polars DataFrame in a tolerant way.

    Some FFBridge endpoints return mixed types for the same field across rows (e.g. a number sometimes
    comes back as a string like "78.022"). Using strict=False avoids hard failures during ingestion.
    """
    df_pd = pd.json_normalize(json_data, sep=sep)
    try:
        # Prefer from_pandas; it's explicit and lets us retry with cleaned dtypes.
        return pl.from_pandas(df_pd, include_index=False)
    except Exception as e:
        # pyarrow/lib conversion can fail when a column is inferred as numeric but contains strings.
        # Example: "Could not convert '78.022' with type str: tried to convert to double"
        if type(e).__name__ != 'ArrowInvalid' and 'ArrowInvalid' not in str(e):
            raise

        df_pd2 = df_pd.copy()
        for col in df_pd2.columns:
            s = df_pd2[col]
            # Only attempt cleanup on object-like columns; numeric columns are fine.
            if getattr(s.dtype, 'kind', None) == 'O' or str(s.dtype) == 'object':
                # If this column contains nested structures (lists/dicts), keep them as-is.
                # These are required for downstream explode/unnest logic (e.g. 'roadsheets', 'teams').
                try:
                    sample = [v for v in s.dropna().head(50).tolist()]
                    has_nested = any(isinstance(v, (list, dict)) for v in sample)
                except Exception:
                    has_nested = False

                if has_nested:
                    continue

                # Otherwise, normalize common French numeric formatting (comma decimal separator) before conversion.
                s_str = s.astype('string')
                s_num_candidate = pd.to_numeric(
                    s_str.str.replace(',', '.', regex=False),
                    errors='coerce'
                )
                non_null = int(s_str.notna().sum())
                num_notna = int(s_num_candidate.notna().sum())

                # If every non-null value successfully converts, keep numeric; otherwise force string dtype
                # to prevent Arrow from trying to build a floating column.
                if non_null > 0 and num_notna == non_null:
                    df_pd2[col] = s_num_candidate
                else:
                    df_pd2[col] = s_str

        # Retry after dtype cleanup. If Arrow still can't handle nested/object columns, bypass Arrow entirely.
        try:
            return pl.from_pandas(df_pd2, include_index=False)
        except Exception:
            return pl.DataFrame(df_pd2.to_dict('records'), strict=False)


# todo: cache requests
def get_ffbridge_data_using_url_licencie(api_urls_d: Dict[str, Tuple[str, bool]], show_progress: bool = True) -> Tuple[Dict[str, pl.DataFrame], Dict[str, Tuple[str, bool]]]:
    """Fetch FFBridge data using URL configuration dictionary
    
    Args:
        api_urls_d: Dictionary mapping API names to (URL, should_cache) tuples
        
    Returns:
        Tuple of (DataFrames dictionary, API URLs dictionary)
    """
    try:
        
        dfs = {}
        nb_deals = None

        if show_progress:
            # Create progress bar
            total_apis = len(api_urls_d)
            progress_bar = st.progress(0)
            progress_text = st.empty()
        
        for idx, (k, (url, should_cache)) in enumerate(api_urls_d.items()):

            if show_progress:
                # Update progress
                progress = (idx + 1) / total_apis
                progress_bar.progress(progress)
                progress_text.text(f"Processing API {idx + 1}/{total_apis}: {k}")
            
            df = get_df_from_api_url_licencie(k, url, should_cache)
    
            dfs[k] = df
            print(f"dfs[{k}] shape: {dfs[k].shape}")
            print(f"dfs[{k}] columns: {dfs[k].columns}")
            print(f"dfs[{k}]:{dfs[k]}")

        if show_progress:
            # Complete progress bar
            progress_bar.progress(1.0)
            progress_text.text("✅ All API requests completed successfully!")
            
            # Clean up progress indicators after a brief delay
            #time.sleep(1)
            progress_bar.empty()
            progress_text.empty()
    except Exception as e:
        print(f"Error getting ffbridge data using url licencie: {e}")
        raise
    return dfs, api_urls_d


@st.cache_data
def _cached_read_parquet(file_path: str) -> pl.DataFrame:
    """Cached parquet file reader for Streamlit
    
    Args:
        file_path: Path to the parquet file
        
    Returns:
        Polars DataFrame containing the parquet data
    """
    return pl.read_parquet(file_path)

def get_df_from_api_url_licencie(k: str, url: str, should_cache: bool) -> pl.DataFrame:
    """Get DataFrame from API URL with optional caching
    
    Args:
        k: API key/name for identification
        url: API URL to fetch data from
        should_cache: Whether to cache the result
        
    Returns:
        Polars DataFrame containing the API response data
    """
    print(f"requesting API: {k}:{url} (cache: {should_cache})")

    # Check for existing parquet cache file first
    from werkzeug.utils import secure_filename
    sanitized_url = secure_filename(url)
    parquet_cache_file = pathlib.Path(st.session_state.cache_dir) / f"{sanitized_url}.parquet"

    if should_cache and parquet_cache_file.exists():
        print(f"Loading {k} from parquet cache: {parquet_cache_file}")
        df = _cached_read_parquet(str(parquet_cache_file))
        
        # Special handling for simultaneous_dealsNumber to set nb_deals
        if k == 'simultaneous_dealsNumber':
            st.session_state.nb_deals = df['nb_deals'][0]
        
        return df  # Skip the match statement and proceed to next iteration

    df = get_df_from_api_name_licencie(k, url)

    # Save to parquet cache if caching is enabled
    if should_cache:
        df.write_parquet(parquet_cache_file)
        print(f"Saved {k} to parquet cache: {parquet_cache_file}")
    
    # Assert that all columns are fully flattened (no List or Struct types remain)
    # todo: use? df.select(pl.col(pl.List, pl.Struct)).is_empty()
    remaining_complex_cols = [(col, df[col].dtype) for col in df.columns if isinstance(df[col].dtype, (pl.List, pl.Struct))]
    print(f"remaining_complex_cols:{remaining_complex_cols}")
    #assert not remaining_complex_cols, f"Found unexploded/unnested columns after cleanup: {remaining_complex_cols}"
    
    return df


def get_df_from_api_name_licencie(k: str, url: str) -> pl.DataFrame:
    """Get DataFrame from API by name with specific processing logic
    
    Args:
        k: API key/name for identification
        url: API URL to fetch data from
        
    Returns:
        Polars DataFrame containing the processed API response data
    """

    # Ensure df is defined even if a branch fails unexpectedly
    df = pl.DataFrame([])

    match k:
        case 'search':
            json_data = make_api_request_licencie(url)
            if json_data is None:
                raise Exception(f"Failed to get data from {url}")
            df = _df_from_json_normalize(json_data, sep='_')
        case 'simultaneous_deals':
            json_datas = []
            for i in range(1, st.session_state.nb_deals+1):
                deal_url = url.format(i=i)
                json_data = make_api_request_licencie(deal_url)
                if json_data is None:
                    raise Exception(f"Failed to get data from {deal_url}")
                
                assert isinstance(json_data, dict), f"Expected a dict, got {type(json_data)}"
                json_datas.append(json_data)
            
            df = _df_from_json_normalize(json_datas, sep='_')
            for exploded_col_name in ['teams_players_name', 'teams_opponents_name']: #['frequencies', 'frequencies_organizations', 'teams_players_name', 'teams_opponents_name']:
                exploded_col = df.explode(exploded_col_name)
                struct_fields = exploded_col[exploded_col_name].struct.fields
                # Rename struct fields first, then unnest
                df = df.with_columns(
                    pl.col(exploded_col_name).list.eval(
                        pl.element().struct.rename_fields([f"{exploded_col_name}_{field}" for field in struct_fields])
                    )
                ).explode(exploded_col_name).unnest(exploded_col_name)
                #print(df)
            
            # Stringify nested struct/list columns so they display readable text instead of "Object"
            # The frequencies column is List[Struct[5]] with fields: ewNote, ewScore, nsNote, nsScore, count
            # We use list.eval with concat_str to build a readable string representation
            # IMPORTANT: Worked on getting frequencies to display readable text instead of "[object Object]" but gave up. Might be bug in Polars or AgGrid.
            for nested_col in ['frequencies', 'frequencies_organizations']:
                if nested_col in df.columns:
                    try:
                        # Use pure Polars expressions to convert List[Struct] to readable string
                        # Format: [EW=score/NS=score, ewNote/nsNote, n=count]; ...
                        df = df.with_columns(
                            pl.col(nested_col).list.eval(
                                pl.concat_str([
                                    pl.lit("[EW="),
                                    pl.when(pl.element().struct.field("ewScore") != "")
                                        .then(pl.element().struct.field("ewScore"))
                                        .otherwise(pl.lit("-")),
                                    pl.lit("/"),
                                    pl.when(pl.element().struct.field("nsScore") != "")
                                        .then(pl.element().struct.field("nsScore"))
                                        .otherwise(pl.lit("-")),
                                    pl.lit(", "),
                                    pl.element().struct.field("ewNote").cast(pl.Utf8),
                                    pl.lit("/"),
                                    pl.element().struct.field("nsNote").cast(pl.Utf8),
                                    pl.lit(", n="),
                                    pl.element().struct.field("count").cast(pl.Utf8),
                                    pl.lit("]"),
                                ])
                            ).list.join("; ").alias(nested_col)
                        )
                    except Exception as e:
                        print(f"Warning: Could not stringify {nested_col}: {e}")
        case 'simultaneous_description_by_organization_id':
            json_datas = []
            for i in range(1, st.session_state.nb_deals+1):
                desc_url = url.format(i=i)
                json_data = make_api_request_licencie(desc_url)
                if json_data is None:
                    raise Exception(f"Failed to get data from {desc_url}")
                
                assert isinstance(json_data, list), f"Expected a list, got {type(json_data)}"
        
                # Add Board column to each record
                for record in json_data:
                    record['Board'] = i
                
                json_datas.extend(json_data)
            
            df = _df_from_json_normalize(json_datas, sep='_')
        case 'simultaneous_dealsNumber':
            json_data = make_api_request_licencie(url)
            if json_data is None:
                raise Exception(f"Failed to get data from {url}")
            
            assert isinstance(json_data, dict), f"Expected a dict, got {type(json_data)}"
            df = _df_from_json_normalize(json_data, sep='_')
            assert len(df) == 1, f"Expected 1 row, got {len(df)}"
            st.session_state.nb_deals = df['nb_deals'][0]
        case 'simultaneous_roadsheets':
            # simultaneous_roadsheets columns:
            # ['roadsheets_deals_contract', 'roadsheets_deals_dealNumber', 'roadsheets_deals_declarant',
            # 'roadsheets_deals_first_card', 'roadsheets_deals_opponentsAvgNote', 'roadsheets_deals_opponentsNote',
            # 'roadsheets_deals_opponentsOrientation', 'roadsheets_deals_opponentsScore', 'roadsheets_deals_result',
            # 'roadsheets_deals_teamAvgNote', 'roadsheets_deals_teamNote', 'roadsheets_deals_teamOrientation',
            # 'roadsheets_deals_teamScore', 'roadsheets_teams_cpt', 'roadsheets_teams_opponents', 'roadsheets_teams_players']
            json_data = make_api_request_licencie(url)
            if json_data is None:
                raise Exception(f"Failed to get data from {url}")
    
            # Create DataFrame from the JSON response. json_data can be a dict or a list.
            df = _df_from_json_normalize(json_data, sep='_')
            
            # Get the struct fields and rename them before unnesting
            exploded_col = df.explode('roadsheets') # https://api.ffbridge.fr/api/v1/simultaneous-tournaments/32178/teams/4230171/roadsheets
            struct_fields = exploded_col['roadsheets'].struct.fields
            
            # Rename struct fields first, then unnest
            df = df.with_columns(
                pl.col('roadsheets').list.eval(
                    pl.element().struct.rename_fields([f"roadsheets_{field}" for field in struct_fields])
                )
            ).explode('roadsheets').unnest('roadsheets')
            
            # Continue with deals if present
            if 'roadsheets_deals' in df.columns:
                struct_fields = df.explode('roadsheets_deals')['roadsheets_deals'].struct.fields
                df = df.with_columns(
                    pl.col('roadsheets_deals').list.eval(
                        pl.element().struct.rename_fields([f"roadsheets_deals_{field}" for field in struct_fields])
                    )
                ).explode('roadsheets_deals').unnest('roadsheets_deals')
            
            # Continue with teams if present
            if 'roadsheets_teams' in df.columns:
                struct_fields = df['roadsheets_teams'].struct.fields
                df = df.with_columns(
                    pl.col('roadsheets_teams').struct.rename_fields([f"roadsheets_teams_{field}" for field in struct_fields])
                ).unnest('roadsheets_teams')

            # Create horizontal columns for player names by orientation
            assert 'roadsheets_teams_players' in df.columns, f"roadsheets_teams_players not found in df"
            assert 'roadsheets_teams_opponents' in df.columns, f"roadsheets_teams_opponents not found in df"
            
            df = df.with_columns([
                pl.col('roadsheets_deals_teamOrientation').str.replace('EO', 'EW') # translate French EO to English EW
            ])
            # df = df.with_columns([
            #     pl.when(pl.col('roadsheets_deals_teamOrientation') == pair_direction)
            #     .then(pl.col('roadsheets_teams_players').list.get(player_index))
            #     .otherwise(pl.col('roadsheets_teams_opponents').list.get(player_index))
            #     .alias(f'roadsheets_player_{pair_direction[player_index].lower()}')
            #     for player_index,pair_direction in [(0,'NS'),(1,'NS'),(0,'EW'),(1,'EW')]
            # ]).drop(['roadsheets_teams_players', 'roadsheets_teams_opponents'])
        case 'simultaneous_tournaments' | 'simultaneous_tournaments_by_organization_id':
            # simultaneous_tournaments columns:
            # ['id', 'label', 'startDate', 'endDate', 'teams', 'simultaneous_id', 'simultaneous_label', 'simultaneous_startDate',
            # 'simultaneous_endDate', 'simultaneous_teams', 'simultaneous_simultaneous_id', 'simultaneous_simultaneous_label',
            # 'simultaneous_simultaneous_startDate', 'simultaneous_simultaneous_endDate', 'simultaneous_simultaneous_teams']
            json_data = make_api_request_licencie(url)
            if json_data is None:
                raise Exception(f"Failed to get data from {url}")
    
            # Create DataFrame from the JSON response. json_data can be a dict or a list.
            df = _df_from_json_normalize(json_data, sep='_')
            
            # Check if we got an empty result (no matches found)
            if df.is_empty():
                raise Exception(f"No data found for {k} from {url}")
            
            # Rename 'id' to 'simultane_id' if it exists
            # Some API responses don't have an 'id' column (e.g. https://api.ffbridge.fr/api/v1/simultaneous-tournaments/2991057)
            if 'id' in df.columns:
                df = df.rename({'id': 'simultane_id'})
            
            # Explode to get individual structs, then get struct fields  
            exploded_col = df.explode('teams')
            struct_fields = exploded_col['teams'].struct.fields
            
            # Rename struct fields first, then unnest
            df = df.with_columns(
                pl.col('teams').list.eval(
                    pl.element().struct.rename_fields([f"team_{field}" for field in struct_fields])
                )
            ).explode('teams').unnest('teams')
            
            df = df.with_columns([
                pl.col('team_orientation').str.replace('EO', 'EW') # translate French EO to English EW
            ])

            # Unnest team_organization if it exists
            if 'team_organization' in df.columns:
                # Rename struct fields first to avoid conflicts
                struct_fields = df['team_organization'].struct.fields
                df = df.with_columns(
                    pl.col('team_organization').struct.rename_fields([f"team_organization_{field}" for field in struct_fields])
                ).unnest('team_organization')
            
            # Explode and unnest team_players if it exists
            if 'team_players' in df.columns:
                # Rename struct fields first to avoid conflicts
                struct_fields = df.explode('team_players')['team_players'].struct.fields
                df = df.with_columns(
                    pl.col('team_players').list.eval(
                        pl.element().struct.rename_fields([f"team_players_{field}" for field in struct_fields])
                    )
                ).explode('team_players').unnest('team_players')
                # todo: split team_players into player and partner using similar logic to below.
                # df = df.with_columns([
                #     pl.when(pl.col('roadsheets_deals_teamOrientation') == pair_direction)
                #     .then(pl.col('roadsheets_teams_players').list.get(player_index))
                #     .otherwise(pl.col('roadsheets_teams_opponents').list.get(player_index))
                #     .alias(f'roadsheets_player_{pair_direction[player_index].lower()}')
                #     for player_index,pair_direction in [(0,'NS'),(1,'NS'),(0,'EW'),(1,'EW')]
                # ]).drop(['roadsheets_teams_players', 'roadsheets_teams_opponents'])
        case 'members':
            # Members data changes frequently, so use should_cache flag to control caching
            json_data = make_api_request_licencie(url)
            if json_data is None:
                raise Exception(f"Failed to get data from {url}")
    
            # Create DataFrame from the JSON response. json_data can be a dict or a list.
            df = _df_from_json_normalize(json_data, sep='_')
            # season is list[struct[7]]
            # regularity_tournament_points is list[struct[7]]
            for exploded_col_name in ['seasons', 'regularity_tournament_points']:
                # Check if column exists and contains struct data
                if exploded_col_name in df.columns:
                    # Check if the column contains any non-null struct data
                    non_null_data = df.filter(pl.col(exploded_col_name).is_not_null())
                    if len(non_null_data) > 0:
                        try:
                            exploded_col = df.explode(exploded_col_name)
                            # Filter out null values before getting struct fields
                            non_null_exploded = exploded_col.filter(pl.col(exploded_col_name).is_not_null())
                            if len(non_null_exploded) > 0:
                                struct_fields = non_null_exploded[exploded_col_name].struct.fields
                                # Rename struct fields first, then unnest
                                df = df.with_columns(
                                    pl.col(exploded_col_name).list.eval(
                                        pl.element().struct.rename_fields([f"{exploded_col_name}_{field}" for field in struct_fields])
                                    )
                                ).explode(exploded_col_name).unnest(exploded_col_name)
                            else:
                                print(f"Column '{exploded_col_name}' contains only null values, skipping struct processing")
                        except Exception as e:
                            print(f"Error processing column '{exploded_col_name}': {e}. Skipping struct processing.")
                    else:
                        print(f"Column '{exploded_col_name}' is empty or all null, skipping struct processing")
                else:
                    print(f"Column '{exploded_col_name}' not found in DataFrame, skipping")
        case _:
            json_data = make_api_request_licencie(url)
            if json_data is None:
                raise Exception(f"Failed to get data from {url} possibly due to data not yet available. Try again in 24 hours.")
    
            # Create DataFrame from the JSON response. json_data can be a dict or a list.
            try:
                df = _df_from_json_normalize(json_data, sep='_')
            except Exception as e:
                raise Exception(f"Failed to create DataFrame from {url}. Data may not yet be available, or the API returned mixed/invalid types. {e}")
            if 'functions' in df.columns: # my_infos['functions'] is a list of null. ignore it.
                df = df.drop('functions')
    # Handle any remaining List or Struct columns that couldn't be processed
    unprocessed_cols = [(col, df[col].dtype) for col in df.columns if isinstance(df[col].dtype, (pl.List, pl.Struct))]
    if unprocessed_cols:
        print(f"unprocessed_cols:{unprocessed_cols}")
        # print(f"⚠️ Converting {len(unprocessed_cols)} unprocessed List/Struct columns to null columns: {[col for col, dtype in unprocessed_cols]}")
        # for col, dtype in unprocessed_cols:
        #     # Convert List(Null) or problematic Struct columns to simple null columns
        #     df = df.with_columns(pl.lit(None).alias(col))
    return df


# todo: clean up this function. use get_ffbridge_date_using_url_licencie() as a template (match statement, cache handling).
def _apply_lancelot_session_meta(meta: Any) -> None:
    """Copy Lancelot session metadata (dataclass or API dict) into session_state."""
    if not isinstance(meta, dict):
        meta = {
            "session_id": meta.session_id,
            "group_id": meta.group_id,
            "org_id": meta.org_id,
            "tournament_date": meta.tournament_date,
            "organization_name": meta.organization_name,
            "game_description": meta.game_description,
            "route_url": meta.route_url,
            "team_id": meta.team_id,
            "pair_direction": meta.pair_direction,
            "opponent_pair_direction": meta.opponent_pair_direction,
            "player_direction": meta.player_direction,
            "partner_direction": meta.partner_direction,
            "player_id": meta.player_id,
            "partner_id": meta.partner_id,
            "player_license_number": meta.player_license_number,
            "partner_license_number": meta.partner_license_number,
            "player_name": meta.player_name,
            "partner_name": meta.partner_name,
            "section_name": meta.section_name,
            "team_number": meta.team_number,
            "game_url": meta.game_url,
        }
    session_id = meta.get("session_id")
    if session_id is not None:
        st.session_state.session_id = int(session_id)
        st.session_state.simultane_id = int(session_id)
    st.session_state.group_id = meta.get("group_id")
    st.session_state.org_id = meta.get("org_id")
    st.session_state.tournament_date = meta.get("tournament_date") or meta.get("game_date")
    st.session_state.organization_name = meta.get("organization_name")
    st.session_state.game_description = meta.get("game_description")
    st.session_state.route_url = meta.get("route_url")
    st.session_state.team_id = meta.get("team_id")
    st.session_state.pair_direction = meta.get("pair_direction")
    st.session_state.opponent_pair_direction = meta.get("opponent_pair_direction")
    st.session_state.player_direction = meta.get("player_direction")
    st.session_state.partner_direction = meta.get("partner_direction")
    incoming_player_id = meta.get("player_id")
    incoming_license = meta.get("player_license_number")
    incoming_lancelot = (
        meta.get("cache_player_id")
        or meta.get("matched_player_id")
        or (
            incoming_player_id
            if incoming_player_id and str(incoming_player_id) != str(incoming_license or "")
            else None
        )
    )
    if incoming_lancelot and not st.session_state.get("lancelot_player_id"):
        st.session_state.lancelot_player_id = str(incoming_lancelot)
    if incoming_license:
        st.session_state.player_license_number = str(incoming_license)
    # Keep the URL/sidebar player_id as the originally requested value
    # (usually a license). Overwriting it with the Lancelot person id
    # rewrites ?player_id=9500754 to 246273 and then filter_dataframe
    # looks up 246273 as a license.
    if not st.session_state.get("player_id"):
        st.session_state.player_id = incoming_license or incoming_player_id
    st.session_state.partner_id = meta.get("partner_id")
    if meta.get("partner_license_number"):
        st.session_state.partner_license_number = meta.get("partner_license_number")
    st.session_state.player_name = meta.get("player_name")
    st.session_state.partner_name = meta.get("partner_name")
    st.session_state.section_name = meta.get("section_name")
    st.session_state.team_number = meta.get("team_number")
    st.session_state.game_url = meta.get("game_url")
    if not st.session_state.get("group_id"):
        st.session_state.group_id = meta.get("group_id")
    if not st.session_state.get("team_id"):
        st.session_state.team_id = meta.get("team_id")


def _usable_results_url(url: Any) -> Optional[str]:
    text = str(url or "").strip()
    if not text.startswith("http"):
        return None
    if "/groups/None/" in text or "/groups/none/" in text:
        return None
    return text


# Sources read from the organizer's website while ffbridge.fr has not published the session.
ORGANIZER_SOURCES = ("bridgeplus", "bridgeinter")


def _organizer_results_url(entry: Optional[Mapping[str, Any]]) -> Optional[str]:
    """Organizer sheet (Bridge+ or BridgeInterNet) for a session ffbridge.fr has not published yet."""
    if not entry:
        return None
    route = _usable_results_url(entry.get("route_url"))
    listed = _usable_results_url(entry.get("results_url") or entry.get("game_url"))
    if entry.get("source") in ORGANIZER_SOURCES or route:
        return route or listed
    return None


def _session_results_url_from_entry(entry: Optional[Mapping[str, Any]]) -> Optional[str]:
    if not entry:
        return None
    organizer = _organizer_results_url(entry)
    if organizer:
        return organizer
    return _usable_results_url(entry.get("results_url") or entry.get("game_url")) or (
        pm_create.ffbridge_results_page_url(
            session_id=entry.get("session_id") or st.session_state.get("session_id"),
            group_id=entry.get("group_id"),
            team_id=entry.get("team_id"),
        )
    )


def _selected_session_entry() -> Optional[Mapping[str, Any]]:
    session_id = st.session_state.get("session_id")
    player_id = st.session_state.get("player_id")
    game_urls = st.session_state.get("game_urls_d") or {}
    if player_id is None or session_id is None:
        return None
    player_games = game_urls.get(str(player_id)) or game_urls.get(player_id) or {}
    try:
        numeric_id = int(session_id)
    except (TypeError, ValueError):
        numeric_id = session_id
    return (
        player_games.get(numeric_id)
        or player_games.get(session_id)
        or player_games.get(str(session_id))
    )


def _sidebar_result_links(
    results_url: Optional[str],
    route_url: Optional[str],
) -> list[tuple[str, str]]:
    """Sidebar result links. One organizer sheet is labeled Roy René only."""
    results = _usable_results_url(results_url)
    route = _usable_results_url(route_url)
    ffbridge_label = chrome_text("ffbridge_result_page", "FFBridge Result Page")
    roy_rene_label = chrome_text("roy_rene_result_page", "Roy René Result Page")
    if route and results == route:
        return [(roy_rene_label, route)]
    links: list[tuple[str, str]] = []
    if results:
        links.append((ffbridge_label, results))
    if route:
        links.append((roy_rene_label, route))
    return links


def _ensure_game_results_url(df: Optional[pl.DataFrame] = None) -> Optional[str]:
    """Resolve and store the public results page for the selected session.

    An unpublished Bridge+ session has no ffbridge.fr page. Its links use the
    organizer sheet instead of a group id left over from another session.
    """
    st.session_state.provisional_results = False
    entry = _selected_session_entry()
    organizer = _organizer_results_url(entry)
    unpublished = bool(
        entry
        and (entry.get("source") in ORGANIZER_SOURCES or entry.get("route_url"))
    )
    if organizer:
        st.session_state.game_url = organizer
        st.session_state.route_url = _usable_results_url(entry.get("route_url")) or organizer
        st.session_state.provisional_results = True
        return organizer
    if unpublished:
        st.session_state.game_url = None
        st.session_state.provisional_results = True
        return None

    current = _usable_results_url(st.session_state.get("game_url"))
    session_id = st.session_state.get("session_id")
    if (
        current
        and session_id is not None
        and "ffbridge.fr" in current
        and f"/sessions/{session_id}" not in current
    ):
        current = None
    if current:
        st.session_state.game_url = current
        return current

    session_id = st.session_state.get("session_id")
    group_id = st.session_state.get("group_id")
    team_id = st.session_state.get("team_id")
    organization_id = st.session_state.get("org_id")
    player_id = st.session_state.get("player_id")
    game_urls = st.session_state.get("game_urls_d") or {}
    entry = None
    if player_id is not None and session_id is not None:
        player_games = game_urls.get(str(player_id)) or game_urls.get(player_id) or {}
        entry = player_games.get(int(session_id)) or player_games.get(session_id)
    if entry:
        from_entry = _session_results_url_from_entry(entry)
        if from_entry:
            st.session_state.game_url = from_entry
            return from_entry
        group_id = group_id or entry.get("group_id")
        team_id = team_id or entry.get("team_id")
        organization_id = organization_id or entry.get("organization_id")

    frame = df if df is not None else st.session_state.get("df")
    if isinstance(frame, pl.DataFrame):
        if not group_id and "group_id" in frame.columns:
            group_id = frame["group_id"].drop_nulls().first()
        if not team_id and "team_id" in frame.columns:
            team_id = frame["team_id"].drop_nulls().first()

    url = pm_create.ffbridge_results_page_url(
        session_id=session_id,
        group_id=group_id,
        team_id=team_id,
    )
    if url is None and session_id is not None and not group_id:
        cache_dir = st.session_state.get("cache_dir")
        try:
            group_id = pm_create.resolve_session_group_id(
                session_id,
                organization_id=organization_id,
                cache_dir=pathlib.Path(cache_dir) if cache_dir else None,
            )
        except requests.RequestException as exc:
            print(
                f"Could not resolve FFBridge results group for session {session_id}: {exc}",
                flush=True,
            )
            group_id = None
        if group_id:
            st.session_state.group_id = group_id
            url = pm_create.ffbridge_results_page_url(
                session_id=session_id,
                group_id=group_id,
                team_id=team_id,
            )
    if url:
        st.session_state.game_url = url
        if group_id:
            st.session_state.group_id = group_id
        if team_id:
            st.session_state.team_id = team_id
    return url


def get_lancelot_session_mldf(player_id: str, session_id: int, game_entry: Dict[str, Any]) -> pl.DataFrame:
    """Build the report mldf for a Lancelot session (shared create path)."""
    built = pm_create.build_lancelot_session_mldf(
        player_id,
        session_id,
        game_entry,
        token=get_lancelot_token(),
        cache_dir=pathlib.Path(st.session_state.cache_dir),
        team_progress=lambda ids: stqdm(ids, desc='Downloading team scores...'),
    )
    _apply_lancelot_session_meta(built.meta)
    if st.session_state.get('debug_mode', False):
        debug_capture_df("lancelot_ranking", built.ranking_df, source=f"results/sessions/{session_id}/ranking")
        debug_capture_df("lancelot_scores", built.scores_df, source=f"results/teams/*/session/{session_id}/scores")
    return built.df


def get_ffbridge_licencie_get_urls(api_urls_d: Dict[str, Tuple[str, bool]]) -> Tuple[Dict[str, pl.DataFrame], Dict[str, Tuple[str, bool]]]:
    """Get FFBridge data using URL configuration and display results
    
    Args:
        api_urls_d: Dictionary mapping API names to (URL, should_cache) tuples
        
    Returns:
        Tuple of (DataFrames dictionary, API URLs dictionary)
    """

    dfs, api_urls_d = get_ffbridge_data_using_url_licencie(api_urls_d)

    # Capture debug snapshots instead of rendering inline (so they persist across reruns).
    if st.session_state.get('debug_mode', False):
        for k, v in dfs.items():
            url = None
            try:
                url = api_urls_d[k][0]
            except Exception:
                url = None
            debug_capture_df(f"{k}", v, source=url)

    return dfs, api_urls_d


def _remember_resolved_player_ids(resolved: Dict[str, Any]) -> None:
    """Store every identifier namespace without changing the public player_id."""
    lancelot_id = resolved.get("player_id") or resolved.get("lancelot_id")
    license_number = resolved.get("player_license_number") or resolved.get("license_number")
    classic_id = resolved.get("classic_person_id")
    if lancelot_id:
        st.session_state.lancelot_player_id = str(lancelot_id)
    if license_number:
        st.session_state.player_license_number = str(license_number)
    elif lancelot_id:
        # A new player without a known license must not keep the previous (or default) one.
        st.session_state.pop("player_license_number", None)
    if classic_id:
        st.session_state.classic_player_id = str(classic_id)


def resolve_url_player_id_param(value: str) -> str:
    """Keep the public ``?player_id=`` value and remember internal aliases.

    The sidebar and shared URLs use the FFBridge license number (e.g.
    ``9500754``). Lancelot APIs and cache files use the person id
    (``246273``). Classic APIs use the migration/person id. Rewriting the
    URL from license to Lancelot id made filter_dataframe look up 246273 as
    a license and produced an empty/wrong report.

    Returns ``value`` unchanged after stashing aliases.
    """
    v = (value or "").strip()
    if re.fullmatch(r"(lancelot|license|classic):\d+", v):
        try:
            _remember_resolved_player_ids(pm_api.resolve_player(v))
        except Exception as e:
            print(f"resolve_url_player_id_param({v!r}): {e}")
        return v
    if not v or not v.isdigit():
        return value  # non-numeric -- definitely not a license number

    if is_lancelot_mode():
        try:
            try:
                resolved = pm_api.resolve_player(f"license:{v}")
            except pm_api.FfbridgeApiClientError:
                resolved = pm_api.resolve_player(v)
            _remember_resolved_player_ids(resolved)
            print(
                f"resolve_url_player_id_param: keeping URL player_id={v!r}; "
                f"lancelot={resolved.get('player_id')!r} "
                f"license={resolved.get('player_license_number')!r}."
            )
        except Exception as e:
            print(f"resolve_url_player_id_param({v!r}): Lancelot resolve failed, "
                  f"falling through to direct lookup: {e}")
        return value


def _games_newest_first(game_urls: Mapping[Any, Mapping[str, Any]]) -> Dict[int, Dict[str, Any]]:
    """Return club games keyed in newest-date-first order."""
    if not game_urls:
        return {}
    ordered = pm_create.sessions_newest_first(
        [
            {**dict(entry), "session_id": key}
            for key, entry in game_urls.items()
        ]
    )
    result: Dict[int, Dict[str, Any]] = {}
    for row in ordered:
        session_id = int(row["session_id"])
        result[session_id] = dict(game_urls[session_id] if session_id in game_urls else row)
        result[session_id]["session_id"] = session_id
    return result


def _latest_session_id(game_urls: Mapping[Any, Mapping[str, Any]]) -> Optional[int]:
    ordered = _games_newest_first(game_urls)
    if not ordered:
        return None
    return next(iter(ordered))


def _player_game_urls() -> Mapping[Any, Any]:
    player_id = st.session_state.get("player_id")
    game_urls = st.session_state.get("game_urls_d") or {}
    if player_id is None:
        return {}
    return game_urls.get(str(player_id)) or game_urls.get(player_id) or {}


def _game_select_options(games: Mapping[Any, Mapping[str, Any]]) -> list[str]:
    """Label the newest game Latest. Older games stay id, description. A game without a report says so."""
    games = _games_newest_first(games)
    latest_id = next(iter(games), None)
    options: list[str] = []
    for session_id, entry in games.items():
        description = entry.get("description")
        if entry.get("no_report"):
            mark = chrome_text("no_report_mark", "(no report: both directions)")
            description = f"{description or ''} {mark}".strip()
        if session_id == latest_id:
            options.append(f"Latest, {description}" if description else "Latest")
        else:
            options.append(f"{session_id}, {description}")
    return options


def _session_id_from_game_option(selection: str) -> Any:
    token = str(selection).split(",")[0].strip()
    if token.lower() == "latest":
        return "latest"
    return int(token)


def _clear_selected_session(*, clear_games: bool = False) -> None:
    """Drop a bookmarked or leftover session so the next load picks the newest game."""
    if clear_games:
        game_urls = st.session_state.get("game_urls_d") or {}
        aliases = {
            str(value)
            for value in (
                st.session_state.get("player_id"),
                st.session_state.get("lancelot_player_id"),
                st.session_state.get("classic_player_id"),
                st.session_state.get("player_license_number"),
            )
            if value is not None
        }
        for alias in aliases:
            game_urls.pop(alias, None)
    st.session_state.session_id = None
    st.session_state.game_to_open = None
    st.session_state.no_report = None
    st.session_state.pop("club_session_ids_selectbox", None)
    st.session_state.pop("_url_loaded_session_key", None)
    _clear_entry_forecast()


def _clear_entry_forecast() -> None:
    """Forget the picked upcoming-game forecast so the game report shows instead."""
    st.session_state.entry_forecast_gsid = None
    st.session_state.pop("entry_forecast_selectbox", None)
    st.session_state.pop("entry_forecast_options", None)


def _populate_game_urls_for_player_lancelot(player_id: str) -> bool:
    """Lancelot branch of populate_game_urls_for_player.

    Session lists come from the shared player-session index via the writer API.
    A live Lancelot login is not required to list games; it is only needed later
    to download missing board scores.
    """
    try:
        listed = pm_api.list_source_sessions(_service_player(player_id))
    except pm_api.FfbridgeApiClientError as e:
        st.session_state.player_search_error = str(e)
        return False

    game_urls: Dict[int, Dict[str, Any]] = {}
    for entry in listed['sessions']:
        session_id = int(entry['session_id'])
        session_entry = {**entry, "session_id": session_id}
        game_urls[session_id] = {
            'description': entry.get('description'),
            'date': entry.get('date'),
            'session_id': session_id,
            'group_id': entry.get('group_id'),
            'organization_id': entry.get('organization_id'),
            'organization_name': entry.get('organization_name') or entry.get('club'),
            'competition_label': entry.get('competition_label'),
            'session_label': entry.get('session_label'),
            'team_id': entry.get('team_id'),
            'source': entry.get('source'),
            'route_url': entry.get('route_url'),
            'results_url': _session_results_url_from_entry(session_entry),
            'no_report': entry.get('no_report'),
        }

    try:
        live = pm_api.last_game(_service_player(player_id))
    except pm_api.FfbridgeApiClientError as e:
        if not game_urls:
            st.session_state.player_search_error = (
                f"Could not determine the current latest game: {e}"
            )
            return False
        live = {"coverage_complete": False}  # the listed games can still be opened
    live_game = live.get("game")
    if live_game:
        live_session_id = int(live_game["session_id"])
        game_urls[live_session_id] = {
            "description": " ".join(
                str(value)
                for value in (
                    live_game.get("date"),
                    live_game.get("competition"),
                    live_game.get("club_name"),
                )
                if value
            ),
            "date": live_game.get("date"),
            "session_id": live_session_id,
            "group_id": live_game.get("group_id"),
            "organization_id": live_game.get("club_code"),
            "organization_name": live_game.get("club_name"),
            "competition_label": live_game.get("competition"),
            "session_label": live_game.get("competition"),
            "team_id": live_game.get("team_id"),
            "results_url": live_game.get("results_url"),
            "no_report": live_game.get("no_report"),
            "listing_source": "live Lancelot latest-game lookup",
        }

    _remember_resolved_player_ids(listed)
    _remember_resolved_player_ids(live)
    ordered = {
        int(row["session_id"]): game_urls[int(row["session_id"])]
        for row in pm_create.sessions_newest_first(game_urls.values())
    }
    st.session_state.game_urls_d[player_id] = ordered
    st.session_state.incomplete_games_d = {
        **(st.session_state.get("incomplete_games_d") or {}),
        player_id: bool(listed.get("incomplete")) or live.get("coverage_complete") is False,
    }
    st.session_state.person_organization_id = None
    return len(ordered) > 0


def _newer_game_notice() -> Optional[str]:
    """What to say when FFBridge could not be read completely for the player's list of games."""
    if not (st.session_state.get("incomplete_games_d") or {}).get(str(st.session_state.get("player_id"))):
        return None
    return chrome_text(
        "newer_game_missing",
        "FFBridge's results could not be read completely just now, so a newer game may be missing.",
    )


def populate_game_urls_for_player(player_id: str) -> bool:
    """Populate st.session_state.game_urls_d for a given player without changing session_id.
    Returns True if games were populated (length > 0), False otherwise.
    """
    if player_id in st.session_state.game_urls_d and st.session_state.game_urls_d[player_id]:
        return True
    return _populate_game_urls_for_player_lancelot(player_id)


def _finalize_mldf_for_report(df: pl.DataFrame) -> bool:
    """Shared report-preparation tail for both API sources.

    Validates the mldf, reduces it to the columns augmentation needs, augments
    (with parquet caching), personalizes via filter_dataframe, and registers the
    result as the 'self' DuckDB view. Returns True on error, False on success.
    """
    if st.session_state.debug_mode:
        debug_capture_df("Final Dataframe", df, source="change_game_state")

    if df['Contract'].is_null().all(): # ouch. e.g. Monday Simultané Octopus
        st.error("No Contract data available. Unable to proceed.")
        return True

    st.session_state.session_id = st.session_state.simultane_id

    if not st.session_state.use_historical_data: # historical data is already fully augmented so skip past augmentations
        with st.spinner('Creating ffbridge data to dataframe...'):
            df = pm_create.augment_and_cache_mldf(
                df,
                st.session_state.session_id,
                st.session_state.player_id,
                cache_dir=pathlib.Path(st.session_state.cache_dir),
                force=False,
                sd_productions=st.session_state.single_dummy_sample_count,
                progress=st.progress(0),
                lock_func=perform_hand_augmentations_queue,
                write_cache=not st.session_state.do_not_cache_df,
                **pm_create.on_demand_lead_caches(),
            )
        if df is not None:
            st.session_state.df_ready = True
        with st.spinner('Writing column names to file...'):
            with open('df_columns.txt','w') as f:
                for col in sorted(df.columns):
                    f.write(col+'\n')

        # personalize to player, partner, opponents, etc.
        st.session_state.df = filter_dataframe(df) #, st.session_state.group_id, st.session_state.session_id, st.session_state.player_id, st.session_state.partner_id)

        # Register DataFrame as 'self' view in the session-specific connection
        set_session_self_table(st.session_state.df)
        print(f"st.session_state.df:{st.session_state.df.columns}")

    return False


def _normalize_session_id_arg(session_id: Any) -> Any:
    """Treat 'latest' (case-insensitive) as None so callers pick the most recent game."""
    if isinstance(session_id, str) and session_id.strip().lower() == 'latest':
        return None
    return session_id


def _report_failure(message: Any) -> bool:
    """Persist a report error across Streamlit reruns and render it now."""
    detail = str(message)
    st.session_state.report_error = detail
    st.error(detail)
    return True


def _attach_session_predictions() -> None:
    """Score the open session and register the predicted frame as DuckDB self."""
    import ffbridge_session_predictions as session_predictions

    df = st.session_state.get("df")
    if df is None:
        return
    session_id = st.session_state.get("session_id")
    if (
        st.session_state.get("predictions_cached")
        and st.session_state.get("predictions_available")
        and st.session_state.get("predictions_session_id") == str(session_id)
    ):
        return
    predicted, info = session_predictions.cached_session_predictions(
        df,
        session_id,
        pm_create.DEFAULT_CACHE_DIR,
    )
    set_session_self_table(predicted)  # before the marks that the predictions are there: a click can end the run here
    st.session_state.df = predicted
    st.session_state.predictions_cached = True
    st.session_state.predictions_available = bool(info.get("predictions_available"))
    st.session_state.predictions_session_id = str(session_id)
    warning = info.get("warning")
    if warning:
        st.sidebar.warning(warning)


def _prepare_chosen_report() -> None:
    """Calculate the figures of the report whose button was clicked.

    A click ends the run that is calculating them. report_to_prepare stays until they are ready or have
    failed, so that the next run calculates them.
    """
    report = st.session_state.report_to_prepare
    if report != st.session_state.button_title:  # another game was opened since
        return
    try:
        if report == "AI_Predictions":
            _attach_session_predictions()
        elif report == "Hand_Expectations":
            attach_hand_expectations(get_session_duckdb_connection(), st.session_state.df)
    except Exception:
        st.session_state.report_to_prepare = None
        raise
    st.session_state.report_to_prepare = None


def _percentages_notice(df: pl.DataFrame) -> Optional[Tuple[str, str]]:
    """Report notice (Chrome key, English default) when percentages are not FFBridge's final ones."""
    if pm_create.PCT_SOURCE_COLUMN in df.columns:
        return (
            "pct_bridgeplus",
            "Percentages are provisional, from the organizer's Bridge+ results: FFBridge has not "
            "published this game yet, and other clubs may still be playing these deals.",
        )
    if df["Pct_NS"].is_null().all():
        return (
            "imp_scored",
            "This game is scored in IMPs, so it has no percentages. The columns that depend on "
            "them are empty.",
        )
    if df["Pct_NS"].cast(pl.Float64, strict=False).fill_null(0.0).eq(0.0).all():
        return (
            "pct_unpublished",
            "FFBridge has not published percentages for this game yet, so they show as 0. "
            "Open the report again once they are published.",
        )
    return None


def _deal_mismatch_notice(df: pl.DataFrame) -> Optional[Tuple[str, str]]:
    """Report notice (Chrome key, English default) when the player's boards don't fit the official deals."""
    if deal_check.deal_mismatch_notice(df) is None:
        return None
    return (
        "deal_mismatch",
        "Some of your boards don't match FFBridge's official deals: your club's results on "
        "them are far from what the deals allow, as if other hands were played. Double "
        "dummy, lead and SuitC figures on those boards are not meaningful, and field "
        "rankings leave them out.",
    )


def _open_without_report(answer: Dict[str, Any], listing: Dict[str, Any]) -> None:
    """Select a game that the player sat in both directions of. Nothing may read the game shown before."""
    _apply_lancelot_session_meta(answer["meta"])
    listing["no_report"] = answer["no_report"]
    st.session_state.tournament_date = str(listing.get("date") or answer["meta"]["game_date"])[:10]
    st.session_state.no_report = answer
    st.session_state.df = None
    st.session_state.df_ready = False
    drop_session_self_table()
    _ensure_game_results_url()
    # Opened: create_ui loads the game of a bookmark only while there is no df.
    st.session_state._url_loaded_session_key = (st.session_state.player_id, st.session_state.session_id)


def _render_no_report(answer: Mapping[str, Any]) -> None:
    """In place of the report: why there is none, the official result, and where to go from here."""
    games = _player_game_urls()
    st.markdown(f"### {games[st.session_state.session_id].get('description') or st.session_state.tournament_date}")
    st.info(answer["no_report_fr" if report_language() == "fr" else "no_report"])
    for label, url in _sidebar_result_links(st.session_state.get("game_url"), st.session_state.get("route_url")):
        st.markdown(f"[{label}]({url})")
    if all(game.get("no_report") for game in games.values()):
        st.markdown(chrome_text(
            "no_report_on_any_game",
            "None of the games in the list has a report: the player sat both North-South and East-West in each of them. "
            "[FFBridge Elo Ratings](https://ffbridge-elo.7nt.info) and "
            "[FFBridge Statistics](https://ffbridge-stats.7nt.info) are not limited to one direction.",
        ))
    else:
        st.markdown(chrome_text(
            "no_report_other_games",
            "Choose another game in the sidebar for a report. The games without one are marked there.",
        ))


def _change_game_state_lancelot(player_id: str, session_id: Optional[int]) -> bool:
    """Lancelot branch of change_game_state. Returns True on error, False on success."""
    st.session_state.no_report = None
    session_id = _normalize_session_id_arg(session_id)
    with st.spinner(f"Retrieving a list of games for {player_id} ..."):
        if not populate_game_urls_for_player(player_id):
            return _report_failure(
                st.session_state.get('player_search_error')
                or f"Could not find any games for {player_id}."
            )
        game_urls = _games_newest_first(st.session_state.game_urls_d[player_id])
        st.session_state.game_urls_d[player_id] = game_urls
        if session_id is None:
            session_id = _latest_session_id(game_urls)
        session_id = int(session_id)
        if session_id not in game_urls:
            return _report_failure(
                f"Session {session_id} not found in games for {player_id}."
            )
        st.session_state.player_id = player_id

    with st.spinner(chrome_text("preparing_report", "Preparing Bridge Game Postmortem Report...")):
        try:
            gen = pm_api.generate_and_wait(_service_player(player_id), session_id=str(session_id))
        except pm_api.FfbridgeApiClientError as e:
            return _report_failure(e)
        sid = str(session_id)
        # The job can build other games of the player too; only this game's row counts.
        row = next(
            (r for r in gen.get("results") or gen.get("sessions") or [] if str(r.get("session_id")) == sid),
            {"status": gen.get("status"), "error": gen.get("error")},
        )
        if row.get("status") == "error":
            return _report_failure(row.get("error") or "Postmortem generate failed.")
        try:
            df = pm_api.postmortem_dataframe(_service_player(player_id), sid)
        except pm_api.FfbridgeApiClientError as e:
            if not e.answer.get("no_report"):
                raise
            _open_without_report(e.answer, game_urls[session_id])
            st.session_state.pop("report_error", None)
            return False
        _remember_resolved_player_ids(gen)
        meta = row.get("meta")
        if not meta:
            meta = pm_api.postmortem_meta(_service_player(player_id), sid)
        _apply_lancelot_session_meta(meta)
        listing = game_urls.get(int(sid)) or game_urls.get(session_id)
        if listing and listing.get("date"):
            st.session_state.tournament_date = str(listing["date"])[:10]
        if st.session_state.debug_mode:
            debug_capture_df("Final Dataframe", df, source="ffbridge_postmortem_api")
        st.session_state.df = filter_dataframe(df)
        st.session_state.report_notice = _percentages_notice(df) or _deal_mismatch_notice(
            st.session_state.df
        )
        st.session_state.df_ready = True
        st.session_state.button_title = "Summarize"
        st.session_state.predictions_cached = False
        st.session_state.pop("predictions_session_id", None)
        _ensure_game_results_url(st.session_state.df)
        set_session_self_table(st.session_state.df)

    st.session_state.pop("report_error", None)
    print(f"=== change_game_state END: SUCCESS - player_id={st.session_state.player_id}, session_id={st.session_state.session_id} ===")
    return False


def change_game_state(player_id: str, session_id: str) -> bool: # todo: rename to session_id?
    """Open a game. Returns True on error.

    A click ends the run that is loading it. game_to_open keeps the choice until the game is open or has
    failed, so that the next run opens it (open_chosen_game): the sidebar shows the new game already, and
    choosing it again would do nothing.
    """
    # Keep player_id stable as a string; other parts of the UI (e.g., game_urls_d keys) depend on this.
    player_id = str(player_id) if player_id is not None else player_id
    session_id = _normalize_session_id_arg(session_id)
    st.session_state.game_to_open = (player_id, session_id)
    st.session_state.deferred_start_report = False  # the latest choice counts

    print(f"=== change_game_state START: player_id={player_id}, session_id={session_id} ===")

    st.markdown('<div style="height: 50px;"><a name="top-of-report"></a></div>', unsafe_allow_html=True)

    try:
        failed = _change_game_state_lancelot(player_id, session_id)
    except Exception as e:
        import traceback
        traceback.print_exc()
        failed = _report_failure(f"Error preparing Lancelot report: {e}")
    st.session_state.game_to_open = None
    return failed


def open_game(player_id: str, session_id: Any) -> bool:
    """Open a game in place of what the page shows. Returns True on error; then no game is open."""
    failed = change_game_state(player_id, session_id)
    if failed:
        st.session_state.session_id = None
        # create_ui must not take this for an address without a game and open the latest one.
        st.session_state._url_loaded_session_key = (str(player_id), None)
    else:
        st.session_state.sql_query_mode = False
    return failed


def open_chosen_game() -> bool:
    """Open the game whose loading was ended by a click. Returns True on error."""
    chosen = st.session_state.get("game_to_open")
    return chosen is not None and open_game(*chosen)


def on_game_url_input_change() -> None:
    """Handle game URL input change event"""
    st.session_state.game_url = st.session_state.game_url_input
    if change_game_state(st.session_state.player_id, None):
        st.session_state.game_url_default = ''
        reset_game_data()


def _search_row_display(row: Mapping[str, Any]) -> Tuple[str, str, str, str]:
    firstname = row.get('person_firstname', '') or row.get('firstname', '') or row.get('first_name', '')
    lastname = row.get('person_lastname', '') or row.get('lastname', '') or row.get('last_name', '')
    player_name = f"{firstname} {lastname}".strip()
    license_number = (
        row.get('person_license_number', '')
        or row.get('license_number', '')
        or row.get('licenseNumber', '')
    )
    player_id = row.get('person_id', '') or row.get('id', '') or row.get('player_id', '')
    if player_name and license_number:
        display_text = f"{player_name} - {license_number}"
    elif player_name:
        display_text = f"{player_name} - {player_id}"
    elif license_number:
        display_text = f"License: {license_number}"
    else:
        display_text = f"Player ID: {player_id}"
    return display_text, str(player_id or ''), str(license_number or ''), player_name


def _player_search_matches_from_df(search_df: pl.DataFrame, query: str) -> List[Tuple[str, str, str, str]]:
    rows = []
    for row in search_df.iter_rows(named=True):
        display_text, player_id, license_number, player_name = _search_row_display(row)
        if not player_id:
            continue
        rows.append({
            "display_text": display_text,
            "player_id": player_id,
            "license_number": license_number,
            "player_name": player_name,
        })
    if rows and not query.isdigit():
        ranked = streamlitlib.rank_named_records(
            rows, query, name_key="player_name", drop_below_threshold=True
        )
        if not ranked:
            ranked = streamlitlib.rank_named_records(rows, query, name_key="player_name")
        rows = ranked
    return [
        (row["display_text"], row["player_id"], row["license_number"], row["player_name"])
        for row in rows
    ]


def _clear_player_search_matches() -> None:
    st.session_state.pop("player_search_matches", None)
    st.session_state.pop("player_search_match_selection", None)
    st.session_state.pop("player_search_query", None)
    st.session_state.pop("show_player_modal", None)


def _name_search_has_multiple_matches() -> bool:
    """True only after a non-numeric name search that returned several people."""
    matches = st.session_state.get("player_search_matches") or []
    query = (st.session_state.get("player_search_input") or "").strip()
    searched = (st.session_state.get("player_search_query") or "").strip()
    if len(matches) <= 1 or not query or query.isdigit():
        return False
    return query == searched


def _apply_resolved_search_player(player_id: str, license_number: str, query: str) -> None:
    """Activate a unique name/ID hit and start the report."""
    if license_number and str(license_number) != query.strip():
        st.session_state.insert_player_search_value = str(license_number)
        st.session_state.player_search_value = str(license_number)

    st.session_state.pop("player_search_error", None)
    _clear_player_search_matches()
    st.session_state.lancelot_player_id = str(player_id)
    if license_number:
        st.session_state.player_license_number = str(license_number)
        st.session_state.player_id = str(license_number)
    else:
        # Never leave the previous player's (or the default) license bound to this one.
        st.session_state.pop("player_license_number", None)
        st.session_state.player_id = str(player_id)
    _clear_selected_session(clear_games=True)
    st.session_state.last_search_query = query
    # Before the list of games is read: a click ends this run, and the next one starts the report.
    st.session_state.deferred_start_report = True
    st.session_state.pop("process_go_button_input", None)
    try:
        has_games = populate_game_urls_for_player(st.session_state.player_id)
    except Exception as e:
        st.session_state.player_search_error = chrome_text(
            "games_load_error",
            "Error loading games for player: {error}",
        ).format(error=e)
        st.session_state.player_id = None
        st.session_state.deferred_start_report = False
        return

    if not has_games:
        if not st.session_state.get("player_search_error"):
            st.session_state.player_search_error = chrome_text(
                "no_games_for_player",
                "No games found for player '{query}'.",
            ).format(query=query)
        st.session_state.player_id = None
        st.session_state.deferred_start_report = False


def player_search_match_change() -> None:
    selected = st.session_state.get("player_search_match_selection")
    matches = st.session_state.get("player_search_matches") or []
    for display_text, player_id, license_number, _player_name in matches:
        if display_text == selected:
            _apply_resolved_search_player(player_id, license_number, display_text)
            return


def player_search_input_on_change_with_query(query: str) -> None:
    """Handle player search with a specific query string"""
    
    if not query or not query.strip():
        _clear_player_search_matches()
        st.session_state.pop("player_search_error", None)
        return
    
    letters = re.sub(r"[^a-z0-9]+", "", query, flags=re.I)
    if len(letters) < 3:
        return
        
    try:
        dfs = {'search': search_members(query)}
        matches = _player_search_matches_from_df(dfs['search'], query)

        if not matches:
            st.session_state.player_search_error = chrome_text(
                "player_not_found",
                "No player found matching '{query}'. Please check the name or license number and try again.",
            ).format(query=query)
            st.session_state.player_id = None
            st.session_state.game_to_open = None
            st.session_state.deferred_start_report = False
            _clear_player_search_matches()
            st.session_state.pop("simultane_id", None)
            st.session_state.session_id = None
            return

        if len(matches) == 1:
            _display, player_id, license_number, _name = matches[0]
            _apply_resolved_search_player(player_id, license_number, query)
            return

        if query.strip().isdigit():
            _clear_player_search_matches()
            return

        # Several people matched: drop the previous player so their report
        # doesn't stay on screen looking like the result of this search.
        _clear_selected_session()
        st.session_state.player_id = None
        st.session_state.pop("lancelot_player_id", None)
        st.session_state.pop("player_license_number", None)
        st.session_state.pop("simultane_id", None)
        st.session_state.deferred_start_report = False
        st.session_state.sql_query_mode = False
        st.session_state.player_search_matches = matches
        st.session_state.player_search_query = query.strip()
        st.session_state.pop("player_search_error", None)
        st.session_state.pop("player_search_match_selection", None)
        return
        
    except Exception as e:
        st.session_state.player_search_error = str(e)
        _clear_player_search_matches()
        st.session_state.player_id = None
        st.session_state.game_to_open = None
        st.session_state.deferred_start_report = False


def player_search_input_on_change() -> None:
    """Search as soon as the license/name box changes (Enter or leaving the box).

    The search itself runs at the top of create_sidebar, so that its messages land in the main window and
    the next run can finish it when a click ends this one.
    """
    input_value = (st.session_state.get("player_search_input") or "").strip()
    if input_value:
        st.session_state.process_go_button_input = input_value
        st.session_state.typed_in_this_run = True
    else:
        st.session_state.pop("process_go_button_input", None)
    st.session_state.player_search_value = input_value
    if not input_value or input_value.isdigit():
        _clear_player_search_matches()



ENTRY_FORECAST_SIMS = 5000
# Display order; a column shows only when the forecast has it (handicap, national).
ENTRY_FORECAST_COLUMNS = [
    "National_Handicap_Rank_Forecast",
    "Handicap_Rank_Forecast",
    "National_Rank_Forecast",
    "Rank_Forecast",
    "Pair",
    "Handicap_Pct_Forecast",
    "Handicap_Bonus",
    "Pct_Forecast",
    "Handicap_P_Win",
    "P_Win",
    "P_Top3",
    "National_Handicap_P_Top10",
    "National_P_Top10",
    "Pair_Elo",
]


@st.cache_data(ttl=600, show_spinner=False)
def _cached_entries_with_forecast(lancelot_id: str, day: str, club_group_ids: Tuple[str, ...]) -> Dict[str, Any]:
    """A player's upcoming entries with forecasts, re-read every 10 minutes.

    When FFBridge hides the player's own entry list, the entry lists of the
    clubs in ``club_group_ids`` are scanned instead. Returns {"private": True}
    when the list is hidden and there are no clubs to scan.
    """
    import ffbridge_entry_list as entry_list

    try:
        rows = entry_list.entries_with_forecast(
            lancelot_id, day, sims=ENTRY_FORECAST_SIMS, club_group_ids=club_group_ids
        )
    except entry_list.EntriesPrivate:
        return {"private": True, "rows": []}
    return {"private": False, "rows": rows}


ENTRY_CLUB_SCAN_LOOKBACK_DAYS = 90


@st.cache_data(ttl=3600, show_spinner=False)
def _club_group_ids_for_codes(club_codes: Tuple[str, ...]) -> Tuple[str, ...]:
    import ffbridge_entry_list as entry_list

    return tuple(entry_list.club_group_ids(club_codes))


def _recent_club_group_ids() -> Tuple[str, ...]:
    """Club groups of the loaded player's games in the last 90 days, for the entry scan.

    Games from the shared index carry the club code but no group, so club
    codes are resolved to the club's current-season groups.
    """
    player_id = st.session_state.get("player_id")
    games = (st.session_state.get("game_urls_d") or {}).get(str(player_id)) or {}
    since = (datetime.now().date() - timedelta(days=ENTRY_CLUB_SCAN_LOOKBACK_DAYS)).isoformat()
    recent = [game for game in games.values() if str(game.get("date") or "")[:10] >= since]
    groups = {str(game["group_id"]) for game in recent if game.get("group_id")}
    codes = tuple(sorted({
        str(game["organization_id"]) for game in recent
        if not game.get("group_id") and str(game.get("organization_id") or "").isdigit()
    }))
    if codes:
        groups.update(_club_group_ids_for_codes(codes))
    return tuple(sorted(groups))


@st.cache_data(ttl=600, show_spinner=False)
def _cached_session_forecast(group_session_id: str) -> Dict[str, Any]:
    import ffbridge_entry_list as entry_list

    return entry_list.forecast_group_session(group_session_id, sims=ENTRY_FORECAST_SIMS)


def _entries_player_name() -> str:
    """'Gilbert Collins' for the selected player, from their license (cached per process).

    Not st.session_state.player_name: that is set when a report loads and can
    still hold the previously selected player.
    """
    license_number = st.session_state.get("player_license_number")
    if not license_number:
        raise ValueError("No license number for the selected player")
    last, first = pm_create._person_name_parts(str(license_number))
    return f"{first} {last}".strip()


def _entry_label(row: Mapping[str, Any]) -> str:
    """One line per entry: date, session, and the player's forecast."""
    when = str(row.get("date") or "")[:16].replace("T", " ")
    name = row.get("label") or row.get("club_name") or row.get("group_session_id")
    if row.get("forecast_error"):
        return f"{when} · {name} · {chrome_text('entry_too_few', 'too few pairs entered yet')}"
    if row.get("forecast_rank") is None:
        return f"{when} · {name}"
    pairs = row.get("pairs") or "?"
    national = ""
    if row.get("national_forecast_rank") is not None:
        rank = row["national_handicap_forecast_rank"] if row.get("handicap_forecast_rank") is not None else row["national_forecast_rank"]
        national = chrome_text("entry_line_national", " · national {nrank}/{npairs}").format(
            nrank=rank, npairs=row.get("national_pairs") or "?")
    if row.get("handicap_forecast_rank") is not None:
        return chrome_text(
            "entry_line_handicap",
            "{when} · {name} · handicap rank {hrank}/{pairs} · {hpct:.1f}% · scratch rank {rank}/{pairs} · {pct:.1f}%",
        ).format(
            when=when, name=name, pairs=pairs,
            hrank=row["handicap_forecast_rank"], hpct=row["handicap_forecast_pct"],
            rank=row["forecast_rank"], pct=row["forecast_pct"],
        ) + national
    return chrome_text(
        "entry_line", "{when} · {name} · rank {rank}/{pairs} · {pct:.1f}%"
    ).format(when=when, name=name, rank=row["forecast_rank"], pairs=pairs, pct=row["forecast_pct"]) + national


def _entry_forecast_on_change() -> None:
    choice = st.session_state.get("entry_forecast_selectbox")
    options = st.session_state.get("entry_forecast_options") or {}
    st.session_state.entry_forecast_gsid = options.get(choice)


def _render_upcoming_entries_sidebar() -> None:
    """Sidebar: the player's upcoming entries and a picker for one session's forecast."""
    lancelot_id = st.session_state.get("lancelot_player_id")
    if not lancelot_id:
        _clear_entry_forecast()
        return
    st.sidebar.markdown("---")
    with st.sidebar:
        with st.spinner(chrome_text("entries_loading", "Reading entries and forecasting...")):
            try:
                data = _cached_entries_with_forecast(
                    str(lancelot_id), datetime.now().date().isoformat(), _recent_club_group_ids()
                )
            except Exception as e:
                _clear_entry_forecast()
                st.error(f"Could not read entries from FFBridge: {e}")
                return
    title = chrome_text("entry_pick", "Upcoming Game Forecasts")
    if data["private"]:
        _clear_entry_forecast()
        st.sidebar.markdown(f"**{title}**")
        st.sidebar.info(chrome_text("entries_private", "This player's entries aren't visible on FFBridge."))
        return
    rows = data["rows"]
    if not rows:
        _clear_entry_forecast()
        st.sidebar.markdown(f"**{title}**")
        st.sidebar.caption(chrome_text("no_entries", "No upcoming entries for {name}.").format(name=_entries_player_name()))
        return
    none_label = chrome_text("entry_none", "— select a game forecast —")
    options = {none_label: None}
    for row in rows:
        options[_entry_label(row)] = str(row["group_session_id"])
    st.session_state.entry_forecast_options = options
    # Also when a game was chosen after the forecast.
    choice = st.session_state.get("entry_forecast_selectbox")
    if choice not in options or options[choice] != st.session_state.get("entry_forecast_gsid"):
        st.session_state.entry_forecast_selectbox = none_label
        st.session_state.entry_forecast_gsid = None
    st.sidebar.selectbox(
        title,
        options=list(options),
        key="entry_forecast_selectbox",
        on_change=_entry_forecast_on_change,
    )
    if any(row.get("found_via_club_scan") for row in rows):
        st.sidebar.caption(chrome_text(
            "entries_club_scan",
            "FFBridge hides this player's entry list; these games were found in the entry lists of their clubs.",
        ))


def _render_entry_forecast(group_session_id: str) -> None:
    """Main area: the full forecast grid for one entered session."""
    with st.spinner(chrome_text("entries_loading", "Reading entries and forecasting...")):
        forecast = _cached_session_forecast(group_session_id)
    session = forecast.get("session") or {}
    when = str(session.get("date") or "")[:16].replace("T", " ")
    st.subheader(chrome_text("entry_forecast_title", "Pre-game forecast: {name}").format(
        name=session.get("label") or session.get("club_name") or group_session_id))
    st.caption(chrome_text(
        "entry_forecast_caption",
        "{when} · {club} · {pairs} pairs entered · entry list read {read_at} UTC",
    ).format(
        when=when,
        club=session.get("club_name") or "",
        pairs=forecast.get("pairs"),
        read_at=str(forecast.get("entry_list_read_at") or "")[:19].replace("T", " "),
    ))
    rows = forecast.get("rows") or []
    if not rows:
        return
    import ffbridge_entry_list as entry_list

    own = entry_list.player_row(forecast, str(st.session_state.get("lancelot_player_id") or ""))
    handicap = forecast.get("scoring") == "handicap"
    national = forecast.get("national")
    present = set(forecast.get("columns") or [])
    columns = [column for column in ENTRY_FORECAST_COLUMNS if column in present]
    df = pl.DataFrame(rows).select(columns).sort("Handicap_Rank_Forecast" if handicap else "Rank_Forecast")
    if handicap:
        st.caption(chrome_text(
            "entry_forecast_handicap_note",
            "Handicap game: handicap % = scratch % + the pair's IV bonus.",
        ))
    if national:
        st.caption(chrome_text(
            "entry_forecast_national_note",
            "National ranks: {pairs} pairs, this club's entries plus {other} pairs from {clubs} other clubs "
            "as they played on {model_date}. FFBridge scores each club's tables on their own, so club % = national %.",
        ).format(
            pairs=national["pairs"], other=national["other_club_pairs"],
            clubs=national["other_clubs"], model_date=national["model_date"],
        ))
    if own is not None:
        if handicap:
            line = chrome_text(
                "entry_forecast_you_handicap",
                "**Your pair:** {pair} — handicap rank {hrank}, {hpct:.1f}% (bonus {bonus:g}) · scratch rank {rank}, {pct:.1f}%",
            ).format(
                pair=own["Pair"], hrank=own["Handicap_Rank_Forecast"], hpct=own["Handicap_Pct_Forecast"],
                bonus=own["Handicap_Bonus"], rank=own["Rank_Forecast"], pct=own["Pct_Forecast"],
            )
        else:
            line = chrome_text(
                "entry_forecast_you", "**Your pair:** {pair} — rank {rank}, {pct:.1f}%"
            ).format(pair=own["Pair"], rank=own["Rank_Forecast"], pct=own["Pct_Forecast"])
        if national:
            line += chrome_text(
                "entry_forecast_you_national_handicap" if handicap else "entry_forecast_you_national",
                " · national handicap rank {nhrank}/{npairs} · national scratch rank {nrank}/{npairs}"
                if handicap else " · national rank {nrank}/{npairs}",
            ).format(
                nhrank=own.get("National_Handicap_Rank_Forecast"),
                nrank=own.get("National_Rank_Forecast"), npairs=national["pairs"],
            )
        st.markdown(line)
    streamlitlib.ShowDataFrameTable(df, key=f"entry_forecast_{group_session_id}", height_rows=min(df.height, 25))
    for warning in forecast.get("warnings") or []:
        st.caption(str(warning))


def club_session_id_on_change() -> None:
    #st.session_state.tournament_session_ids_selectbox = None # clear tournament index whenever club index changes. todo: doesn't seem to update selectbox with new index.
    selection = st.session_state.get("club_session_ids_selectbox")
    if selection is None:
        return  # the box of the previous player, which the browser shows until the next one is drawn
    session_id = _session_id_from_game_option(selection)
    st.session_state.entry_forecast_gsid = None
    if st.session_state.get("typed_in_this_run"):
        # Chosen and typed during one wait of the page: which came first is unknown. The typed player counts;
        # create_sidebar opens this game when the text leads to nobody.
        st.session_state.game_to_open = (st.session_state.player_id, session_id)
        return
    st.session_state.pop("process_go_button_input", None)  # typed before
    open_game(st.session_state.player_id, session_id)


ASSISTANT_LOGO_URL = 'https://github.com/BSalita/ffbridge-postmortem/blob/master/assets/logo_assistant.gif?raw=true' # must have raw=true for github url.


def render_sidebar_brand(title: str) -> None:
    """Gif and short title at the top of the sidebar, as in MortyBridgeChatbot."""
    logo_url = st.session_state.get("assistant_logo", ASSISTANT_LOGO_URL)
    st.sidebar.markdown(
        (
            '<div style="display:flex;align-items:center;gap:0.6rem;margin:0 0 0.75rem 0;">'
            f'<img src="{logo_url}" alt="Morty" width="40" height="40" '
            'style="width:2.5rem;height:2.5rem;border-radius:50%;flex:0 0 auto;">'
            f'<div style="font-size:1.05rem;font-weight:700;line-height:1.25;">{title}</div>'
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def create_sidebar() -> None:
    """Legacy function - use app.create_sidebar instead"""
    if 'app' in st.session_state:
        st.session_state.app.create_sidebar()
    else:
        # Fallback for backward compatibility - basic sidebar
        # Build caption is the git commit of this file, not Docker mtime.
        render_sidebar_brand("FFBridge Postmortem")
        st.sidebar.caption(f"Build:{st.session_state.get('app_datetime', '')}")
        st.sidebar.text_input(
            "FFBridge license number or name",
            on_change=player_search_input_on_change,
            placeholder=st.session_state.get('player_license_number', ''),
            key='player_search_input',
            help="Digits-only license or Lancelot id, or a fuzzy player name.",
        )


# Legacy functions removed - functionality moved to class-based approach


def initialize_website_specific() -> None:
    """Initialize website-specific settings and configurations"""

    st.session_state.assistant_logo = 'https://github.com/BSalita/ffbridge-postmortem/blob/master/assets/logo_assistant.gif?raw=true', # 🥸 todo: put into config. must have raw=true for github url.
    st.session_state.guru_logo = 'https://github.com/BSalita/ffbridge-postmortem/blob/master/assets/logo_guru.png?raw=true', # 🥷todo: put into config file. must have raw=true for github url.
    #st.session_state.game_url_default = 'https://ffbridge.fr/competitions/results/groups/7878/sessions/107118/pairs/3976783'
    #st.session_state.game_url_default = 'https://licencie.ffbridge.fr/#/resultats/simultane/34424/details/4818526?orgId=1634'
    st.session_state.game_name = 'ffbridge'
    #st.session_state.game_url = st.session_state.game_url_default
    
    # Initialize FFBridge Bearer Token from .env file
    initialize_ffbridge_bearer_token()
    
    # todo: put filenames into a .json or .toml file?
    st.session_state.rootPath = pathlib.Path('e:/bridge/data')
    st.session_state.ffbridgePath = st.session_state.rootPath.joinpath('ffbridge')
    #st.session_state.favoritesPath = pathlib.joinpath('favorites'),
    st.session_state.savedModelsPath = st.session_state.rootPath.joinpath('SavedModels')

    show_morty_intro()
    app_info()
    return


# Everything below here is the standard mlBridge code.


# this version of perform_hand_augmentations_locked() uses self for class compatibility, older versions did not.
def perform_hand_augmentations_queue(augmenter_instance, hand_augmentation_work: Any) -> None:
    """Perform hand augmentations queue processing
    
    Args:
        augmenter_instance: The augmenter instance calling this method
        hand_augmentation_work: Work item for hand augmentation processing
    """
    if hasattr(st.session_state, 'app') and st.session_state.app:
        return st.session_state.app.perform_hand_augmentations_queue(augmenter_instance, hand_augmentation_work)
    else:
        # Fallback to original behavior
        sys.path.append(str(pathlib.Path.cwd().joinpath('streamlitlib')))
        import streamlitlib
        return streamlitlib.perform_queued_work(augmenter_instance, hand_augmentation_work, "Hand analysis")


# Legacy function - now handled by the base class
def augment_df(df: pl.DataFrame) -> pl.DataFrame:
    """Legacy function - use app.augment_df instead"""
    if 'app' in st.session_state:
        return st.session_state.app.augment_df(df)
    else:
        # Fallback for backward compatibility
        with st.spinner('Augmenting data...'):
            augmenter = AllAugmentations(df,None,sd_productions=st.session_state.single_dummy_sample_count,progress=st.progress(0),lock_func=perform_hand_augmentations_queue)
            df, hrs_cache_df = augmenter.perform_all_augmentations()
        return df


# Legacy function - now handled by the base class
def read_configs() -> Dict[str, Any]:
    """Legacy function - use app.read_configs instead"""
    if 'app' in st.session_state:
        return st.session_state.app.read_configs()
    else:
        # Fallback for backward compatibility
        st.session_state.default_favorites_file = pathlib.Path('default.favorites.json')
        st.session_state.player_id_custom_favorites_file = pathlib.Path(f'favorites/{st.session_state.player_id}.favorites.json')
        st.session_state.debug_favorites_file = pathlib.Path('favorites/debug.favorites.json')

        if st.session_state.default_favorites_file.exists():
            with open(st.session_state.default_favorites_file, 'r') as f:
                favorites = json.load(f)
            st.session_state.favorites = favorites
        else:
            st.session_state.favorites = None

        if st.session_state.player_id_custom_favorites_file.exists():
            with open(st.session_state.player_id_custom_favorites_file, 'r') as f:
                player_id_favorites = json.load(f)
            st.session_state.player_id_favorites = player_id_favorites
        else:
            st.session_state.player_id_favorites = None

        if st.session_state.debug_favorites_file.exists():
            with open(st.session_state.debug_favorites_file, 'r') as f:
                debug_favorites = json.load(f)
            st.session_state.debug_favorites = debug_favorites
        else:
            st.session_state.debug_favorites = None
        
        return getattr(st.session_state, 'favorites', {})


# Legacy function - now handled by the base class
def process_prompt_macros(sql_query: str) -> str:
    """Legacy function - use app.process_prompt_macros instead"""
    if 'app' in st.session_state:
        return st.session_state.app.process_prompt_macros(sql_query)
    else:
        # Fallback for backward compatibility
        replacements = {
            '{Player_Direction}': getattr(st.session_state, 'player_direction', None),
            '{Partner_Direction}': getattr(st.session_state, 'partner_direction', None),
            '{Pair_Direction}': getattr(st.session_state, 'pair_direction', None),
            '{Opponent_Pair_Direction}': getattr(st.session_state, 'opponent_pair_direction', None)
        }
        for old, new in replacements.items():
            if new is None:
                continue
            sql_query = sql_query.replace(old, new)
        return sql_query


# Legacy function - now handled by the base class
def write_report() -> None:
    """Legacy function - use app.write_report instead"""
    if 'app' in st.session_state:
        st.session_state.app.write_report()
    else:
        # Fallback - use standard report generation
        st.error("No app instance found for report generation")


# Legacy function - now handled by the base class
def ask_sql_query() -> None:
    """Legacy function - use app.ask_sql_query instead"""
    if 'app' in st.session_state:
        st.session_state.app.ask_sql_query()
    else:
        # Fallback for backward compatibility
        if st.session_state.show_sql_query:
            with st.container():
                with bottom():
                    st.chat_input('Enter a SQL query e.g. SELECT PBN, Contract, Result, N, S, E, W', key='main_prompt_chat_input', on_submit=chat_input_on_submit)


# Legacy function - now handled by the base class
def create_ui() -> None:
    """Legacy function - use app.create_ui instead"""
    if 'app' in st.session_state:
        st.session_state.app.create_ui()
    else:
        # Fallback for backward compatibility
        create_sidebar()
        if not st.session_state.sql_query_mode:
            if st.session_state.session_id is not None:
                write_report()
        ask_sql_query()


def drop_session_self_table(con=None) -> None:
    if con is None:
        con = get_session_duckdb_connection()
    when_connection_free(lambda: con.unregister("self"))
    when_connection_free(lambda: con.execute('DROP TABLE IF EXISTS "self"'))


def set_session_self_table(df: pl.DataFrame) -> None:
    """Make df the session's DuckDB table "self".

    A native table, not a registered Polars frame: a session frame has
    ~6,800 columns, and each report query on the registered frame costs
    ~0.1 s against ~0.01 s on the table. The copy costs ~0.3 s once per
    load, and a report runs ~40 queries.

    st.session_state is used only before the old table goes: a click ends the
    run wherever it is used, and the session would be left without a table.
    """
    con = get_session_duckdb_connection()
    drop_session_self_table(con)
    when_connection_free(lambda: con.register("_self_frame", df))
    try:
        when_connection_free(lambda: con.execute('CREATE TABLE "self" AS SELECT * FROM _self_frame'))
    finally:
        when_connection_free(lambda: con.unregister("_self_frame"))


def render_score_source_for_session(pdf_assets: list) -> None:
    """Contract, luck, lead or play: where the pair's score came from, board by board and over the session."""
    frame = None
    try:
        con = get_session_duckdb_connection()
        names = [row[0] for row in when_connection_free(lambda: con.sql("DESCRIBE self").fetchall())]
        columns = ", ".join(f'"{name}"' for name in columns_to_read(names, "Boards_I_Played"))
        frame = when_connection_free(lambda: con.sql(f"SELECT {columns} FROM self").pl())
    except Exception as exc:  # the report goes on without this section
        print(f"score source: session table unavailable: {exc}")
    render_score_source_section(st, frame, getattr(st.session_state, "pair_direction", None), "Boards_I_Played",
                                report_language(), pdf_assets=pdf_assets)


# Legacy function - now handled by the base class
def render_replay_section_for_session(source: str, pdf_assets: list) -> None:
    """The replay-robot section for the loaded session: the player's boards from "self" beside Morty's replay."""
    direction = getattr(st.session_state, "pair_direction", None)
    player_boards = None
    if direction in ("NS", "EW"):
        try:
            player_boards = when_connection_free(lambda: get_session_duckdb_connection().sql(
                f"SELECT Board, Contract, Pct_{direction} AS Pct FROM self WHERE Boards_I_Played = True").pl())
        except Exception as exc:  # the section still shows Morty's own results
            print(f"replay robots: player boards unavailable: {exc}")
    render_replay_section(st, source, getattr(st.session_state, "session_id", None), direction, player_boards,
                          pdf_assets)


# Visitors type SQL on this page, so it works on the session's own tables only: DuckDB opens no file, no other
# database and no extension, and SQL can't change the settings back. Locked after connect, not in its config: that
# would leave the file ':memory:' in the app's folder open to SQL, as a temporary folder would be ('': none).
def open_session_duckdb():
    con = duckdb.connect(config={'memory_limit': DEFAULT_SQL_MEMORY_LIMIT, 'temp_directory': ''})
    lock_down_duckdb(con)
    return con


def get_session_duckdb_connection():
    """Legacy function - use app.get_session_duckdb_connection instead"""
    if 'app' in st.session_state:
        return st.session_state.app.get_session_duckdb_connection()
    else:
        # Fallback for backward compatibility
        if 'con' not in st.session_state or st.session_state.con is None:
            st.session_state.con = open_session_duckdb()
            print(f"Created new DuckDB connection for session")
        return st.session_state.con


# Legacy function - now handled by the base class
def initialize_session_state() -> None:
    """Legacy function - use app.initialize_session_state instead"""
    if 'app' not in st.session_state:
        st.session_state.app = FFBridgeApp()
    # The app will handle its own initialization


# Legacy function - now handled by the base class
def reset_game_data() -> None:
    """Legacy function - use app.reset_game_data instead"""
    if 'app' in st.session_state:
        st.session_state.app.reset_game_data()
    # Otherwise, the app will handle its own reset


def app_info() -> None:
    """Display app information"""
    st.caption(f"Project lead is Robert Salita research@AiPolice.org. Code written in Python. UI written in streamlit. Data engine is polars. Query engine is duckdb. Bridge lib is endplay. Self hosted using Cloudflare Tunnel. Repo:https://github.com/BSalita/ffbridge-postmortem")
    st.caption(f"App:{st.session_state.app_datetime} Query Params:{st.query_params.to_dict()} Environment:{os.getenv('STREAMLIT_ENV','')}")
    from mlBridge.package_versions import package_versions_line
    st.caption(package_versions_line())
    try:
        from mlBridge.dds_ddss import engine_caption
        st.caption(engine_caption())
    except Exception as exc:
        st.caption(f"DDS: endplay (ddss status unavailable: {exc})")
    return


def main() -> None:
    """Main application entry point"""
    st.session_state.typed_in_this_run = False  # the callbacks of this run are done: a game chosen from now on comes after the text
    st.set_page_config(page_icon=ASSISTANT_LOGO_URL, layout="wide", initial_sidebar_state="expanded")
    if 'app' not in st.session_state:
        st.session_state.app = FFBridgeApp()
    st.session_state.app.main()
    return


class FFBridgeApp(PostmortemBase):
    """FFBridge Streamlit application."""
    
    def __init__(self):
        super().__init__()
        # App-specific initialization

    def get_session_duckdb_connection(self):
        """The session's connection (open_session_duckdb). PostmortemBase opens it through this method too."""
        if st.session_state.get('db_connection') is None:
            st.session_state.db_connection = open_session_duckdb()
        return st.session_state.db_connection

    def chat_input_on_submit(self):
        """The visitor's SQL, stopped after the statistics apps' time limit."""
        if open_chosen_game():  # asked while that game was loading
            return
        with sql_time_limit(self.get_session_duckdb_connection(), time.monotonic()):
            super().chat_input_on_submit()

    def render_score_source(self, pdf_assets: list) -> None:
        """Where the pair's score came from (mlBridgeScoreSourceReport)."""
        render_score_source_for_session(pdf_assets)

    def render_replay_robots(self, pdf_assets: list) -> None:
        """Morty AI (replay) on this session, board by board in the player's seats (mlBridgeShadowLib)."""
        render_replay_section_for_session("ffbridge", pdf_assets)
    
    def main(self):
        """Main application entry point - shows Morty messages on first load."""
        st.set_page_config(page_icon=ASSISTANT_LOGO_URL, layout="wide", initial_sidebar_state="expanded")
        # Inject CSS for green Go button FIRST, before any content renders.
        # This prevents the red flash when the button first appears.
        self._inject_sidebar_button_css()
        
        if 'first_time' not in st.session_state:
            st.session_state.first_time = True
            self.initialize_session_state()
        # Always call create_ui so Morty messages show on first load when player_id is None
        self.create_ui()
    
    def _inject_sidebar_button_css(self):
        """Inject CSS to style sidebar primary buttons green."""
        st.markdown(
            """
            <style>
            /* Make primary sidebar buttons (e.g., Go) green.
               Streamlit has used different DOM attributes across versions, so we target a few. */
            [data-testid="stSidebar"] button[kind="primary"],
            [data-testid="stSidebar"] button[data-testid="stBaseButton-primary"],
            [data-testid="stSidebar"] button[data-testid="baseButton-primary"],
            /* Most robust: our Go is a form submit, so style any button inside a sidebar form */
            [data-testid="stSidebar"] form button,
            [data-testid="stSidebar"] [data-testid="stForm"] button,
            [data-testid="stSidebar"] [data-testid="stFormSubmitButton"] button {
                background-color: #2e7d32 !important;
                border-color: #2e7d32 !important;
                color: #ffffff !important;
            }
            [data-testid="stSidebar"] button[kind="primary"]:hover,
            [data-testid="stSidebar"] button[data-testid="stBaseButton-primary"]:hover,
            [data-testid="stSidebar"] button[data-testid="baseButton-primary"]:hover,
            [data-testid="stSidebar"] form button:hover,
            [data-testid="stSidebar"] [data-testid="stForm"] button:hover,
            [data-testid="stSidebar"] [data-testid="stFormSubmitButton"] button:hover {
                background-color: #1b5e20 !important;
                border-color: #1b5e20 !important;
                color: #ffffff !important;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )
    
    def _report_results(self) -> dict:
        """Results of the report's queries by query text, until the page has another game or other hand expectations."""
        source = st.session_state.get('df'), st.session_state.get('hand_expectations_request')
        kept = st.session_state.get('report_results')
        if kept is None or kept[0] is not source[0] or kept[1] != source[1]:
            kept = st.session_state.report_results = (*source, {})
        return kept[2]

    def ShowDataFrameTable(self, df, key, query='SELECT * FROM self', show_sql_query=True, height_rows=4,
                           hourglass_on_row_click=False):
        """The shared class's method, with a cheaper check that the session's table exists.

        The shared one lists all ~6,800 columns before each of the ~40 queries of a report.
        The report's own queries (key sql_query_*) run once for a game, not again at every click.
        """
        if key.startswith(VISITOR_SQL_KEY):
            return show_visitor_answer(self.get_session_duckdb_connection(), query, key, height_rows)
        if show_sql_query and st.session_state.show_sql_query:
            st.text(f"SQL Query: {query}")
        if 'from "self"' not in query.lower():
            query = query.replace('FROM self', 'FROM "self"').replace('from self', 'FROM "self"')
        if 'from "self"' not in query.lower() and not query_reads_own_table(query):
            query = 'FROM "self" ' + query
        results = self._report_results() if key.startswith('sql_query_') else {}
        try:
            if query not in results:
                con = self.get_session_duckdb_connection()
                try:
                    when_connection_free(lambda: con.execute('SELECT 1 FROM "self" LIMIT 0').fetchall())
                except Exception:
                    st.info("Data is loading... Please wait for processing to complete.")
                    return None
                results[query] = cast_numeric_display_columns(when_connection_free(lambda: con.sql(query).pl()))
            result_df = results[query]
            st.text(f"Result is a dataframe of {len(result_df)} rows.")
            streamlitlib.ShowDataFrameTable(
                result_df, key, height_rows=height_rows, hourglass_on_row_click=hourglass_on_row_click
            )
        except Exception as e:
            st.error(f"duckdb exception: error:{e} query:{query}")
            return None
        return result_df

    def ask_sql_query(self):
        """Only show SQL query textbox after the report is fully rendered."""
        # Don't show during initial load (no player selected)
        if st.session_state.get('player_id') is None:
            return
        # Don't show if no session/game selected
        if st.session_state.get('session_id') is None:
            return
        # Don't show if report data isn't available yet
        if getattr(st.session_state, 'df', None) is None:
            return
        # Don't show while report is still rendering
        if st.session_state.get('report_rendering', False):
            return
        # Don't show if show_sql_query is disabled
        if not st.session_state.get('show_sql_query', False):
            return
        # All conditions met - show the SQL query input
        self.ask_standard_sql_query()
    
    def initialize_session_state(self):
        """Initialize FFBridge-specific session state."""
        # First initialize common session state
        self.initialize_common_session_state()

        # Persist augmented dataframes to cache/df-{session_id}-{player_id}.parquet
        # (PostmortemBase defaults do_not_cache_df to True). Besides speeding up
        # revisits, the parquet cache is the data source exposed by
        # MortyBridgeMCP's FFBridge postmortem tools.
        st.session_state.do_not_cache_df = False

        # Show SQL query starts unchecked; ?show_sql_query=1 overrides below.
        st.session_state.show_sql_query = False

        # Default before URL params are applied; URL ?player_id=... will override below.
        st.session_state.player_id = None

        # Classic is deprecated. A bookmarked ?api_source= cannot switch backends.
        st.session_state.api_source = API_SOURCE_LANCELOT

        cache_dir = 'cache'
        pathlib.Path(cache_dir).mkdir(exist_ok=True, parents=True)
        st.session_state.cache_dir = cache_dir

        # Initialize FFBridge Bearer Token
        initialize_ffbridge_bearer_token()
        
        # Initialize website-specific components
        self.initialize_website_specific()
        self.reset_game_data()

        # Apply URL query params last so they override any defaults set above
        # (e.g. ?player_id=...&session_id=...&debug_mode=1).
        apply_url_params_to_session_state()
        ensure_report_language()

        # ?player_id= in shared URLs is usually a license number. Resolve
        # aliases here so generate/filter can use Lancelot/Classic ids, but
        # keep the public player_id as the requested value so the URL is
        # not rewritten from 9500754 to 246273.
        url_pid = st.session_state.get('player_id')
        if url_pid:
            resolve_url_player_id_param(str(url_pid))
        
    def reset_game_data(self):
        """Reset FFBridge-specific game data."""
        # First reset common game data
        self.reset_common_game_data()
        
        # FFBridge-specific defaults
        ffbridge_defaults = {
            'organization_name_default': None,
            'team_id_default': None,
            'player_license_number_default': '9500754',  # default to my license number
            'partner_license_number_default': None,
            'route_url_default': None,
        }
        
        for key, value in ffbridge_defaults.items():
            if key not in st.session_state:
                st.session_state[key] = value
        
        # FFBridge-specific session variables
        ffbridge_session_vars = {
            'organization_name': st.session_state.organization_name_default,
            'team_id': st.session_state.team_id_default,
            'player_license_number': st.session_state.player_license_number_default,
            'partner_license_number': st.session_state.partner_license_number_default,
            'lancelot_player_id': None,
            'classic_player_id': None,
            'route_url': st.session_state.route_url_default,
            'game_urls_d': {},
            'person_organization_id': None,
            'nb_deals': None,
            'deferred_start_report': False,  # Flag to defer report generation until after sidebar refresh
            'game_to_open': None,  # (player_id, session_id) of the game that is loading, see change_game_state
            'report_to_prepare': None,  # see _prepare_chosen_report
            'report_error': None,
            'no_report': None,
        }
        
        for key, value in ffbridge_session_vars.items():
            st.session_state[key] = value

    def initialize_website_specific(self):
        """Initialize FFBridge-specific components."""
        st.session_state.assistant_logo = ASSISTANT_LOGO_URL
        st.session_state.guru_logo = 'https://github.com/BSalita/ffbridge-postmortem/blob/master/assets/logo_guru.png?raw=true'
        st.session_state.game_name = 'ffbridge'
        
        # Initialize paths
        st.session_state.rootPath = pathlib.Path('e:/bridge/data')
        st.session_state.ffbridgePath = st.session_state.rootPath.joinpath('ffbridge')
        st.session_state.savedModelsPath = st.session_state.rootPath.joinpath('SavedModels')

        # Intro messages are now displayed in create_ui() when player_id is None

    def create_ui(self):
        """Creates the main UI structure for FFBridge."""
        self.create_sidebar()
        if st.session_state.get("report_error"):
            st.error(st.session_state.report_error)
        # If a new player was entered, refresh sidebar first then start report
        if st.session_state.get('deferred_start_report', False):
            # Ensure games are available
            if st.session_state.player_id is not None:
                try:
                    populate_game_urls_for_player(str(st.session_state.player_id))
                    # Start report on first available game
                    game_urls = st.session_state.game_urls_d.get(st.session_state.player_id, {})
                    if len(game_urls) > 0:
                        failed = open_game(
                            str(st.session_state.player_id), None
                        )
                        # Not before: change_game_state notes the game first, and a click can come between the two.
                        st.session_state.deferred_start_report = False
                        if failed:
                            return
                        st.session_state.sql_query_mode = False
                        # Defer clearing search inputs to before widget creation
                        st.session_state.clear_player_search = True
                        # Immediately rerun so the report renders without requiring Go
                        st.rerun()
                        return
                    else:
                        # No games found for this player. Keep a more specific message if one was
                        # already set (e.g. the Lancelot logged-in-user-only limitation).
                        st.session_state.deferred_start_report = False
                        if not st.session_state.get('player_search_error'):
                            st.session_state.player_search_error = chrome_text(
                                "no_games_for_id",
                                "No games found for player ID '{player_id}'.",
                            ).format(player_id=st.session_state.player_id)
                        st.session_state.player_id = None
                except Exception as e:
                    st.session_state.deferred_start_report = False
                    error_msg = str(e)
                    # Get the original search query for better error messages
                    search_query = st.session_state.get('last_search_query', '')
                    
                    # Make error messages more user-friendly
                    if "No data found" in error_msg or "simultaneous" in error_msg.lower():
                        if search_query:
                            st.session_state.player_search_error = f"No valid game data found for '{search_query}'. The player may not exist or may not have any accessible games."
                        else:
                            st.session_state.player_search_error = "No valid game data found. The player may not exist or may not have any accessible games."
                    else:
                        st.session_state.player_search_error = f"Error loading player data: {error_msg}"
                    st.session_state.player_id = None
                    # Clear stale tournament/session state
                    if hasattr(st.session_state, 'simultane_id'):
                        del st.session_state.simultane_id
                    st.session_state.session_id = None
                    if hasattr(st.session_state, 'last_search_query'):
                        del st.session_state.last_search_query
        # URL-driven auto-load: when ?player_id=X[&session_id=Y] is in the URL on cold load,
        # session_state has the ids but the report data (df) hasn't been fetched yet because
        # the user never clicked the game-selector dropdown. Mirror that dropdown's effect
        # by calling change_game_state once for the URL-specified pair, then rerun so the
        # report renders cleanly. When session_id is omitted or 'latest', change_game_state
        # auto-picks the player's most recent game -- same as the sidebar license path.
        # Tracking key avoids re-loading on every script rerun.
        url_session_key = (
            str(st.session_state.player_id) if st.session_state.player_id is not None else None,
            int(st.session_state.session_id) if st.session_state.session_id is not None else None,
        )
        if (url_session_key[0] is not None
                and getattr(st.session_state, 'df', None) is None
                and st.session_state.get('_url_loaded_session_key') != url_session_key):
            st.session_state._url_loaded_session_key = url_session_key
            try:
                # url_session_key[0] is the public id from the URL (license
                # or Lancelot). Aliases were stashed in initialize_session_state.
                failed = open_game(
                    url_session_key[0], url_session_key[1]
                )
                if failed:
                    return
                st.rerun()
                return
            except Exception as e:
                print(f"URL auto-load failed for {url_session_key}: {e}")
                import traceback
                traceback.print_exc()
                _report_failure(
                    f"Failed to auto-load report for player_id={url_session_key[0]}, "
                    f"session_id={url_session_key[1]}: {e}"
                )
                # Clear session_id so we fall through to the dropdown UX instead of looping.
                st.session_state.session_id = None

        if not st.session_state.sql_query_mode:
            # Show Morty instructions if no player is selected
            if st.session_state.player_id is None:
                # Display intro messages when no player is selected
                # Display any persistent error message first
                if hasattr(st.session_state, 'player_search_error'):
                    st.error(st.session_state.player_search_error)
                
                show_morty_intro()
                app_info()
            elif st.session_state.get("entry_forecast_gsid"):
                try:
                    _render_entry_forecast(str(st.session_state.entry_forecast_gsid))
                except Exception as e:
                    st.error(f"Entry forecast failed for group session {st.session_state.entry_forecast_gsid}: {e}")
            elif st.session_state.session_id is not None:
                st.session_state.report_rendering = True
                # Hidden machine-readable metadata for automation tools
                # (e.g. ffbridge_postmortem_generator.py). Emitted BEFORE the (slow)
                # write_report() runs so the CLI can race this tag against
                # any st.error() alert and bail out fast on a bad URL.
                _td = st.session_state.get('tournament_date') or ''
                _pid = st.session_state.get('player_id') or ''
                _sid = st.session_state.get('session_id')
                _sid_str = '' if _sid is None else str(_sid)
                _no_report = st.session_state.get('no_report')
                st.markdown(
                    f'<span id="cli-game-meta" '
                    f'data-game-date="{_td}" '
                    f'data-player-id="{_pid}" '
                    f'data-session-id="{_sid_str}" '
                    f'data-no-report="{both_ways.REASON if _no_report else ""}" '
                    f'style="display:none;"></span>',
                    unsafe_allow_html=True,
                )
                try:
                    if (_notice := _newer_game_notice()) and _sid_str == str(_latest_session_id(_player_game_urls())):
                        st.warning(_notice)
                    if _no_report:
                        _render_no_report(_no_report)
                    else:
                        print(f"Starting report generation for player_id={st.session_state.player_id}, session_id={st.session_state.session_id}")
                        self.write_report()
                        print(f"Report generation completed successfully")
                except Exception as e:
                    print(f"Exception during report generation: {e}")
                    import traceback
                    traceback.print_exc()
                    st.error(f"Error generating report: {str(e)}")
                finally:
                    st.session_state.report_rendering = False
                    
        self.ask_sql_query()
        # Always render debug section (when enabled) so it doesn't disappear on reruns.
        render_debug_expander()

        # Re-inject CSS at the end to ensure it overrides any theme styles applied during render.
        self._inject_sidebar_button_css()

        # Mirror current sidebar state into the URL bar so the page is shareable/bookmarkable
        # and reloading preserves the selected player, game, and developer settings.
        sync_session_state_to_url_params()

    def create_sidebar(self):
        """Create FFBridge-specific sidebar."""
        self.read_configs()
        ensure_report_language()
        render_sidebar_brand(chrome_text("sidebar_title", "FFBridge Postmortem"))
        st.sidebar.caption(f"Build:{st.session_state.app_datetime}")
        st.sidebar.selectbox(
            chrome_text("language", "Language"),
            options=["en", "fr"],
            format_func=_language_option_label,
            key="report_language",
        )
        
        # Process a license or name typed in the search box OUTSIDE sidebar context (so output goes to main window)
        # It is deleted when the search is done: a click ends this run, and the next one searches again.
        if hasattr(st.session_state, 'process_go_button_input'):
            input_value = st.session_state.process_go_button_input
            
            # Processing the license in main context (so output goes to main window)
            
            # If it's a license number (numeric), look up the player and generate report
            if input_value.isdigit():
                try:
                    # Make API call to find the player by license number
                    dfs = {'search': search_members(input_value)}
                    
                    if len(dfs['search']) == 0:
                        st.error(chrome_text(
                            "license_not_found",
                            "License number '{license}' not found.",
                        ).format(license=input_value))
                    elif len(dfs['search']) == 1:
                        # Exactly one player found. Keep the license as the
                        # public player_id so the URL stays shareable.
                        row = list(dfs['search'].iter_rows(named=True))[0]
                        lancelot_or_classic_id = row['person_id']
                        license_number = (
                            row.get('person_license_number')
                            or row.get('license_number')
                            or input_value
                        )
                        st.session_state.pop("player_search_error", None)  # of the search before
                        st.session_state.lancelot_player_id = str(lancelot_or_classic_id)
                        st.session_state.player_id = str(license_number or lancelot_or_classic_id)
                        if license_number:
                            st.session_state.player_license_number = str(license_number)
                        
                        # Refresh live latest-game data, then populate the sidebar.
                        _clear_selected_session(clear_games=True)
                        has_games = populate_game_urls_for_player(st.session_state.player_id)
                        
                        if not has_games:
                            # A more specific message (e.g. Lancelot logged-in-user-only) may
                            # already be queued for the sidebar; don't duplicate it here.
                            if not st.session_state.get('player_search_error'):
                                st.error(chrome_text(
                                    "no_games_for_license",
                                    "No games found for license number '{license}'.",
                                ).format(license=input_value))
                            st.session_state.player_id = None
                            del st.session_state.process_go_button_input
                            return
                        
                        # Store the original search query for error messages
                        st.session_state.last_search_query = input_value
                        st.session_state.deferred_start_report = True
                        del st.session_state.process_go_button_input
                        return
                    else:
                        # Multiple players found - this shouldn't happen with exact license numbers
                        st.error(chrome_text(
                            "multiple_players",
                            "Multiple players found for license '{license}'. This is unexpected.",
                        ).format(license=input_value))
                        
                except Exception as e:
                    st.error(chrome_text(
                        "license_lookup_error",
                        "Error looking up license {license}: {error}",
                    ).format(license=input_value, error=e))
            else:
                # If it's a search term, trigger search to show dialog
                player_search_input_on_change_with_query(input_value)
            st.session_state.pop('process_go_button_input', None)

        # After the typed player: that is the later choice.
        open_chosen_game()
        
        # Modal dialog just updates the textbox - user must press Enter to generate report

        # Player search with modal dialog
        # Initialize session state for text input if not exists (only use session state, not value= param)
        if 'player_search_input' not in st.session_state:
            st.session_state.player_search_input = ''
        
        # Insert a resolved license number into the textbox before instantiation if flagged
        # (set when a name search resolved to a single player). Takes precedence over the
        # clear flag which the report-start path also sets.
        if st.session_state.get('insert_player_search_value'):
            st.session_state.player_search_input = st.session_state.insert_player_search_value
            st.session_state.player_search_value = st.session_state.insert_player_search_value
            del st.session_state.insert_player_search_value
            st.session_state.pop('clear_player_search', None)
        # Clear the text input value before instantiation if flagged
        elif st.session_state.get('clear_player_search'):
            st.session_state.player_search_input = ''
            st.session_state.player_search_value = ''
            del st.session_state.clear_player_search
            
        # The search runs when the box changes (Enter or leaving the box); there is no Go button.
        # Several name matches are listed right under it, and picking one loads that report.
        matches = st.session_state.get('player_search_matches') or []
        show_match_selectbox = _name_search_has_multiple_matches()
        st.sidebar.text_input(
            chrome_text("license_label", "FFBridge license number or name"),
            key='player_search_input',
            on_change=player_search_input_on_change,
            placeholder=chrome_text("license_placeholder", "9500754 or Robert Salita"),
            help=chrome_text(
                "license_help",
                "Digits-only license or Lancelot id, or a fuzzy player name.",
            ),
        )
        if show_match_selectbox:
            st.sidebar.selectbox(
                chrome_text("matching_players", "Matching players ({count})").format(count=len(matches)),
                options=[match[0] for match in matches],
                index=None,
                placeholder=chrome_text("select_player", "Select the player"),
                key="player_search_match_selection",
                on_change=player_search_match_change,
                help=chrome_text(
                    "select_player_help",
                    "Several people matched. Pick one to load their report.",
                ),
            )

        # Display any search error in the sidebar
        if hasattr(st.session_state, 'player_search_error'):
            st.sidebar.error(st.session_state.player_search_error)
        
        matches = st.session_state.get('player_search_matches') or []
        if len(matches) == 1:
            _display, player_id, license_number, _name = matches[0]
            _apply_resolved_search_player(player_id, license_number, _display)
            st.rerun()
        
        # If a player is selected but games haven't been loaded yet, try to populate them
        if (st.session_state.player_id is not None and
            st.session_state.player_id not in st.session_state.game_urls_d):
            try:
                populate_game_urls_for_player(str(st.session_state.player_id))
            except Exception as e:
                print(f"Auto-populate games failed for player {st.session_state.player_id}: {e}")

        self.read_configs()

        player_id_key = str(st.session_state.player_id) if st.session_state.player_id is not None else None
        if player_id_key is not None and player_id_key in st.session_state.game_urls_d:
            games = _games_newest_first(st.session_state.game_urls_d[player_id_key])
            st.session_state.game_urls_d[player_id_key] = games
            options = _game_select_options(games)
            current = st.session_state.get("session_id")
            current_index = next(
                (i for i, key in enumerate(games) if str(key) == str(current)),
                0,
            )
            desired = options[current_index] if options else None
            if desired and st.session_state.get("club_session_ids_selectbox") not in options:
                st.session_state.club_session_ids_selectbox = desired
            st.sidebar.selectbox(
                chrome_text("choose_game", "Choose a club game."),
                index=current_index,
                options=options,
                on_change=club_session_id_on_change,
                key='club_session_ids_selectbox'
            )
            # Show a small verification of how many games are available
            st.sidebar.caption(
                chrome_text("games_found", "Games found: {count}").format(count=len(games))
            )
            if notice := _newer_game_notice():
                st.sidebar.warning(notice)

        results_url = _ensure_game_results_url()
        for label, url in _sidebar_result_links(results_url, st.session_state.get("route_url")):
            st.sidebar.markdown(f"[{label}]({url})")
        # Download Personalized Report PDF button placeholder (below the link button)
        st.session_state.pdf_link = st.sidebar.empty()

        _render_upcoming_entries_sidebar()

        # df can still be that of the game before: after an unknown name, or a game that can't be opened.
        if st.session_state.get("favorites") and st.session_state.get("df") is not None and st.session_state.get("session_id") is not None:
            st.sidebar.markdown("---")
            st.sidebar.write(chrome_text(
                "favorite_prompts",
                "Favorites",
            ))
            for key, button in st.session_state.favorites["Buttons"].items():
                label = localized_field(button, "title", str(button.get("title") or key))
                help_text = localized_field(button, "help", str(button.get("help") or ""))
                if st.sidebar.button(label, help=help_text or None, key=key):
                    st.session_state.sql_query_mode = False
                    st.session_state.entry_forecast_gsid = None
                    st.session_state.button_title = key
                    st.session_state.report_to_prepare = key
            _prepare_chosen_report()
            sidebar_ai_auctions_link("ffbridge")

        # Other Morty websites
        st.sidebar.markdown("---")
        st.sidebar.markdown(f"**{chrome_text('other_sites', 'Other Morty websites')}**")
        st.sidebar.markdown("🔗 [Bridge Chatbot](https://chat.7nt.info)")
        st.sidebar.markdown("🔗 [ACBL Elo Ratings](https://acbl-elo.7nt.info)")
        st.sidebar.markdown("🔗 [ACBL Postmortem](https://acbl.postmortem.chat)")
        st.sidebar.markdown("🔗 [ACBL Statistics](https://acbl-stats.7nt.info)")
        st.sidebar.markdown("🔗 [FFBridge Elo Ratings](https://ffbridge-elo.7nt.info)")
        st.sidebar.markdown("🔗 [FFBridge Postmortem](https://ffbridge.postmortem.chat)")
        st.sidebar.markdown("🔗 [FFBridge Statistics](https://ffbridge-stats.7nt.info)")
        st.sidebar.markdown("🔗 [PBN/LIN Postmortem](https://pbn.postmortem.chat)")

        st.sidebar.markdown("---")
        st.sidebar.checkbox(
            chrome_text("show_sql_query", "Show SQL query"),
            value=st.session_state.show_sql_query,
            key='show_sql_query_checkbox',
            on_change=sql_query_on_change,
        )

        # Separator above Developer Settings
        st.sidebar.markdown("---")

        # Developer Settings moved to bottom
        with st.sidebar.expander('Developer Settings', False):
            st.number_input(
                "Single Dummy Samples Count",
                min_value=1,
                max_value=100,
                value=st.session_state.single_dummy_sample_count,
                on_change=single_dummy_sample_count_on_change,
                key='single_dummy_sample_count_number_input'
            )

            if can_clear_cache() and st.button('Clear Cache', help='Clear cached files'):
                clear_cache()

            if st.session_state.debug_favorites is not None:
                st.session_state.debug_player_id_names = st.session_state.debug_favorites[
                    'SelectBoxes']['Player_IDs']['options']
                if len(st.session_state.debug_player_id_names):
                    st.selectbox(
                        "Debug Player List", 
                        options=st.session_state.debug_player_id_names, 
                        placeholder=st.session_state.player_id,
                        on_change=debug_player_id_names_change, 
                        key='debug_player_id_names_selectbox'
                    )

            st.checkbox(
                'Enable Debug Mode',
                value=st.session_state.debug_mode,
                key='debug_mode_checkbox',
                on_change=debug_mode_on_change,
                help='Show SQL used to query dataframes.'
            )

def initialize_ffbridge_bearer_token() -> None:
    """Load configured tokens without making startup depend on FFBridge login.

    Numeric player resolution and session listing use the shared index. Name
    search authenticates lazily through ``_validated_lancelot_token``; missing
    board downloads authenticate in the writer process.
    """
    if st.session_state.get('_lancelot_auth_initialized'):
        return
    st.session_state._lancelot_auth_initialized = True
    st.session_state.lancelot_token_valid = False
    st.session_state.logged_in_player_id = None
    st.session_state.logged_in_license_number = None
    st.session_state.logged_in_lancelot_id = None

    load_dotenv()
    st.session_state.ffbridge_bearer_token = os.getenv('FFBRIDGE_BEARER_TOKEN_LANCELOT')
    st.session_state.ffbridge_easi_token = os.getenv('FFBRIDGE_EASI_TOKEN')


if __name__ == "__main__":
    main()
