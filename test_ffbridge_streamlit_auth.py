import unittest
from contextlib import nullcontext
from unittest.mock import Mock, patch

import polars as pl
import requests

import ffbridge_streamlit as app


class SessionState(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name, value):
        self[name] = value


class StreamlitLancelotRoutingTests(unittest.TestCase):
    def test_default_source_is_lancelot_without_health_based_fallback(self):
        self.assertEqual(app.auto_detect_api_source(), app.API_SOURCE_LANCELOT)
        self.assertTrue(app.is_lancelot_mode())

    def test_stored_classic_source_is_ignored(self):
        state = SessionState(api_source="classic")
        with patch.object(app.st, "session_state", state):
            self.assertEqual(app.get_api_source(), app.API_SOURCE_LANCELOT)

    def test_classic_api_requests_are_disabled(self):
        with self.assertRaises(RuntimeError):
            app.make_api_request_licencie("https://api.ffbridge.fr/api/v1/members/1")

    def test_startup_loads_tokens_without_authenticating(self):
        state = SessionState()
        with (
            patch.object(app.st, "session_state", state),
            patch.object(app, "load_dotenv"),
            patch.dict(
                app.os.environ,
                {
                    "FFBRIDGE_BEARER_TOKEN_LANCELOT": "configured-token",
                    "FFBRIDGE_EASI_TOKEN": "configured-easi",
                },
            ),
            patch.object(
                app.pm_create,
                "ensure_lancelot_auth",
                side_effect=AssertionError("startup must not authenticate"),
            ),
        ):
            app.initialize_ffbridge_bearer_token()

        self.assertEqual(state["ffbridge_bearer_token"], "configured-token")
        self.assertEqual(state["ffbridge_easi_token"], "configured-easi")
        self.assertFalse(state["lancelot_token_valid"])

    def test_numeric_license_uses_index_before_live_person_search(self):
        state = SessionState(
            api_source=app.API_SOURCE_LANCELOT,
            logged_in_lancelot_id=None,
            logged_in_license_number=None,
            logged_in_player_id=None,
        )
        indexed = pl.DataFrame(
            [
                {
                    "person_id": "246273",
                    "person_firstname": "",
                    "person_lastname": "",
                    "person_license_number": "9500754",
                    "person_migration_id": 597539,
                }
            ],
            schema=app._LANCELOT_SEARCH_SCHEMA,
        )
        with (
            patch.object(app.st, "session_state", state),
            patch.object(
                app,
                "_license_lookup_from_index_or_api",
                return_value=indexed,
            ),
            patch.object(
                app,
                "_search_persons_lancelot",
                side_effect=AssertionError("known license must not call Lancelot"),
            ),
        ):
            result = app.search_members("9500754")

        self.assertEqual(result["person_id"].to_list(), ["246273"])

    def test_indexed_game_list_does_not_require_login(self):
        state = SessionState(
            lancelot_token_valid=False,
            game_urls_d={},
        )
        listed = {
            "player_id": "246273",
            "player_license_number": "9500754",
            "classic_person_id": "597539",
            "sessions": [
                {
                    "session_id": "300749",
                    "description": "2026-08-17 Octopus",
                    "date": "2026-08-17",
                    "listing_source": "shared Lancelot player-session index",
                }
            ],
        }
        with (
            patch.object(app.st, "session_state", state),
            patch.object(app.pm_api, "list_source_sessions", return_value=listed),
            patch.object(
                app.pm_api,
                "last_game",
                return_value={
                    "player_id": "246273",
                    "player_license_number": "9500754",
                    "found": False,
                    "game": None,
                },
            ),
        ):
            result = app._populate_game_urls_for_player_lancelot("9500754")

        self.assertTrue(result)
        self.assertIn(300749, state["game_urls_d"]["9500754"])
        self.assertNotIn("player_search_error", state)

    def test_live_today_game_is_newer_than_stale_index(self):
        state = SessionState(lancelot_token_valid=True, game_urls_d={})
        listed = {
            "player_id": "246273",
            "player_license_number": "9500754",
            "sessions": [
                {
                    "session_id": "282839",
                    "description": "2026-08-25 Rondes de France",
                    "date": "2026-08-25",
                }
            ],
        }
        live = {
            "player_id": "246273",
            "player_license_number": "9500754",
            "found": True,
            "game": {
                "session_id": "300753",
                "date": "2026-08-31",
                "competition": "Simultané Octopus",
                "group_id": "21333",
                "club_code": "5802079",
                "club_name": "Bridge Club Levallois Perret",
                "team_id": 15158159,
                "results_url": "https://www.ffbridge.fr/result/300753",
            },
        }
        with (
            patch.object(app.st, "session_state", state),
            patch.object(app.pm_api, "list_source_sessions", return_value=listed),
            patch.object(app.pm_api, "last_game", return_value=live),
        ):
            result = app._populate_game_urls_for_player_lancelot("9500754")

        self.assertTrue(result)
        games = state["game_urls_d"]["9500754"]
        self.assertEqual(list(games), [300753, 282839])
        self.assertEqual(app._latest_session_id(games), 300753)

    def test_without_any_game_the_failed_search_is_an_error(self):
        state = SessionState(game_urls_d={})
        with (
            patch.object(app.st, "session_state", state),
            patch.object(app.pm_api, "list_source_sessions", return_value={"player_id": "246273", "sessions": []}),
            patch.object(app.pm_api, "last_game", side_effect=app.pm_api.FfbridgeApiClientError("read timeout")),
        ):
            self.assertFalse(app._populate_game_urls_for_player_lancelot("9500754"))
        self.assertIn("read timeout", state["player_search_error"])

    def test_generation_error_is_saved_for_the_next_rerun(self):
        state = SessionState(
            game_urls_d={"9500754": {300749: {}}},
            debug_mode=False,
        )
        error = app.pm_api.FfbridgeApiClientError("writer generation failed")
        with (
            patch.object(app.st, "session_state", state),
            patch.object(app.st, "spinner", side_effect=lambda *_a, **_k: nullcontext()),
            patch.object(app.st, "error") as show_error,
            patch.object(app, "populate_game_urls_for_player", return_value=True),
            patch.object(app.pm_api, "generate_and_wait", side_effect=error),
        ):
            failed = app._change_game_state_lancelot("9500754", 300749)

        self.assertTrue(failed)
        self.assertEqual(state["report_error"], "writer generation failed")
        show_error.assert_called_once_with("writer generation failed")

    def test_the_heading_never_comes_from_another_game(self):
        other = {"session_id": "300001", "status": "error", "error": "300001 failed", "meta": {"player_direction": "W"}}
        state = SessionState(player_id="9500754", game_urls_d={"9500754": {300749: {}}}, debug_mode=False)
        with (
            patch.object(app.st, "session_state", state),
            patch.object(app.st, "spinner", side_effect=lambda *_a, **_k: nullcontext()),
            patch.object(app.st, "error") as show_error,
            patch.object(app, "populate_game_urls_for_player", return_value=True),
            patch.object(app.pm_api, "generate_and_wait", return_value={"status": "completed", "results": [other]}),
            patch.object(
                app.pm_api, "postmortem_meta", return_value={"session_id": "300749", "player_direction": "N"}
            ) as own_meta,
            patch.object(app.pm_api, "postmortem_dataframe", return_value=pl.DataFrame({"Pct_NS": [0.5]})),
            patch.object(app, "filter_dataframe", return_value=pl.DataFrame({"Pct_NS": [0.5]})),
            patch.object(app, "_ensure_game_results_url"),
            patch.object(app, "set_session_self_table"),
        ):
            failed = app._change_game_state_lancelot("9500754", 300749)

        self.assertFalse(failed)
        show_error.assert_not_called()
        own_meta.assert_called_once_with("license:9500754", "300749")
        self.assertEqual((state["player_direction"], state["session_id"]), ("N", 300749))

    def test_deferred_report_failure_does_not_immediately_rerun(self):
        state = SessionState(
            player_id="9500754",
            deferred_start_report=True,
            game_urls_d={"9500754": {300749: {}}},
            report_error=None,
        )
        view = object.__new__(app.FFBridgeApp)
        view.create_sidebar = Mock()
        with (
            patch.object(app.st, "session_state", state),
            patch.object(app.st, "error"),
            patch.object(app.st, "rerun") as rerun,
            patch.object(app, "populate_game_urls_for_player", return_value=True),
            patch.object(app, "change_game_state", return_value=True),
        ):
            view.create_ui()

        rerun.assert_not_called()
        self.assertFalse(state["deferred_start_report"])

    def test_unpublished_session_links_use_the_organizer_sheet(self):
        route = (
            "https://www.bridgeplus.com/nos-simultanes/resultats/"
            "?p=route/S202719/5802079/A/212"
        )
        state = SessionState(lancelot_token_valid=True, game_urls_d={})
        listed = {
            "player_id": "246273",
            "player_license_number": "9500754",
            "sessions": [
                {
                    "session_id": "900202719",
                    "description": "2026-10-13 Roy René Bridge+",
                    "date": "2026-10-13",
                    "source": "bridgeplus",
                    "group_id": None,
                    "route_url": route,
                    "results_url": route,
                }
            ],
        }
        with (
            patch.object(app.st, "session_state", state),
            patch.object(app.pm_api, "list_source_sessions", return_value=listed),
            patch.object(
                app.pm_api,
                "last_game",
                return_value={"found": False, "game": None},
            ),
        ):
            app._populate_game_urls_for_player_lancelot("9500754")
        stored = state["game_urls_d"]["9500754"][900202719]
        self.assertEqual(stored["results_url"], route)
        self.assertEqual(stored["route_url"], route)

        state["player_id"] = "9500754"
        state["session_id"] = 900202719
        state["group_id"] = "21333"
        state["team_id"] = 15106224
        state["game_url"] = (
            "https://www.ffbridge.fr/competitions/results/groups/"
            "21333/sessions/900202719/pairs/15106224"
        )
        with patch.object(app.st, "session_state", state):
            url = app._ensure_game_results_url()
        self.assertEqual(url, route)
        self.assertEqual(state["game_url"], route)
        self.assertEqual(state["route_url"], route)
        self.assertTrue(state["provisional_results"])
        from mlBridge.mlBridgePostmortemLib import standard_report_title
        state["player_name"] = "Robert SALITA"
        state["player_license_number"] = "9500754"
        with patch.object(app.st, "session_state", state):
            self.assertEqual(
                standard_report_title(),
                "Provisional Results: Bridge Game Postmortem Report "
                "Personalized for Robert SALITA (9500754)",
            )
        self.assertEqual(
            app._sidebar_result_links(url, state["route_url"]),
            [("Roy René Result Page", route)],
        )
        ffbridge_page = (
            "https://www.ffbridge.fr/competitions/results/groups/"
            "21333/sessions/300749/pairs/15106224"
        )
        self.assertEqual(
            app._sidebar_result_links(ffbridge_page, route),
            [
                ("FFBridge Result Page", ffbridge_page),
                ("Roy René Result Page", route),
            ],
        )

    def test_results_url_is_rebuilt_from_session_group_when_meta_lacks_it(self):
        state = SessionState(
            session_id=300749,
            org_id="5802079",
            team_id=15106224,
            game_url=None,
            cache_dir="cache",
            game_urls_d={},
        )
        with (
            patch.object(app.st, "session_state", state),
            patch.object(
                app.pm_create,
                "resolve_session_group_id",
                return_value="21333",
            ),
        ):
            url = app._ensure_game_results_url()
        self.assertEqual(
            url,
            "https://www.ffbridge.fr/competitions/results/groups/"
            "21333/sessions/300749/pairs/15106224",
        )
        self.assertEqual(state["game_url"], url)

    def test_missing_session_does_not_break_results_link_lookup(self):
        state = SessionState(
            session_id=993420,
            game_url=None,
            cache_dir="cache",
            game_urls_d={},
        )
        error = requests.HTTPError("404 Client Error")
        error.response = Mock(status_code=404)
        with (
            patch.object(app.st, "session_state", state),
            patch.object(
                app.pm_create,
                "resolve_session_group_id",
                side_effect=error,
            ),
        ):
            url = app._ensure_game_results_url()
        self.assertIsNone(url)
        self.assertIsNone(state.get("game_url"))

    def test_broken_none_group_url_is_rejected(self):
        self.assertIsNone(
            app._usable_results_url(
                "https://www.ffbridge.fr/competitions/results/groups/"
                "None/sessions/300749/pairs/1"
            )
        )

    def test_newest_game_is_labeled_latest_and_written_that_way_in_the_url(self):
        games = {
            282792: {"date": "2026-06-01", "description": "2026-06-01 Ronde"},
            282839: {"date": "2026-08-25", "description": "2026-08-25 Rondes de France"},
        }
        options = app._game_select_options(games)
        self.assertEqual(
            options,
            [
                "Latest, 2026-08-25 Rondes de France",
                "282792, 2026-06-01 Ronde",
            ],
        )
        self.assertEqual(app._session_id_from_game_option(options[0]), "latest")
        self.assertEqual(app._session_id_from_game_option(options[1]), 282792)

        state = SessionState(
            player_id="9500754",
            game_urls_d={"9500754": games},
            session_id=282839,
        )
        with patch.object(app.st, "session_state", state):
            self.assertEqual(app._serialize_session_id(282839), "latest")
            self.assertEqual(app._serialize_session_id(282792), "282792")
            self.assertIsNone(app._serialize_session_id(None))
        self.assertIsNone(app.SIDEBAR_URL_PARAM_MAP["session_id"]["parser"]("latest"))

    def test_latest_session_is_newest_date_not_first_list_item(self):
        june_first = {
            282792: {"date": "2026-06-01", "description": "2026-06-01 Ronde"},
            282839: {"date": "2026-08-25", "description": "2026-08-25 Rondes de France"},
            300751: {"date": "2026-08-24", "description": "2026-08-24 Octopus"},
        }
        ordered = app._games_newest_first(june_first)
        self.assertEqual(list(ordered), [282839, 300751, 282792])
        self.assertEqual(app._latest_session_id(june_first), 282839)

    def test_omitted_session_loads_august_not_june(self):
        june_first = {
            282792: {"date": "2026-06-01", "description": "2026-06-01 Ronde"},
            282839: {"date": "2026-08-25", "description": "2026-08-25 Rondes de France"},
        }
        state = SessionState(
            game_urls_d={"9500754": june_first},
            debug_mode=False,
        )
        with (
            patch.object(app.st, "session_state", state),
            patch.object(app.st, "spinner", side_effect=lambda *_a, **_k: nullcontext()),
            patch.object(app, "populate_game_urls_for_player", return_value=True),
            patch.object(
                app.pm_api,
                "generate_and_wait",
                return_value={
                    "status": "ok",
                    "session_id": "282839",
                    "results": [{
                        "session_id": "282839",
                        "meta": {
                            "session_id": 282839,
                            "tournament_date": "2026-06-01",
                        },
                    }],
                },
            ) as generate,
            patch.object(app.pm_api, "postmortem_dataframe", return_value=pl.DataFrame({"Pct_NS": [0.5]})),
            patch.object(app, "filter_dataframe", return_value=pl.DataFrame()),
            patch.object(app, "_ensure_game_results_url"),
            patch.object(app, "get_session_duckdb_connection", return_value=Mock()),
        ):
            failed = app._change_game_state_lancelot("9500754", None)

        self.assertFalse(failed)
        generate.assert_called_once()
        self.assertEqual(generate.call_args.args[0], "license:9500754")
        self.assertEqual(generate.call_args.kwargs["session_id"], "282839")
        self.assertEqual(state["session_id"], 282839)
        self.assertEqual(state["tournament_date"], "2026-08-25")

    def test_go_clears_a_bookmarked_june_session(self):
        state = SessionState(
            session_id=282792,
            club_session_ids_selectbox="282792, 2026-06-01 Ronde",
            _url_loaded_session_key=("9500754", 282792),
            player_id="9500754",
            game_urls_d={"9500754": {282792: {"date": "2026-06-01"}}},
        )
        with patch.object(app.st, "session_state", state):
            app._clear_selected_session(clear_games=True)
        self.assertIsNone(state["session_id"])
        self.assertNotIn("club_session_ids_selectbox", state)
        self.assertNotIn("_url_loaded_session_key", state)
        self.assertNotIn("9500754", state["game_urls_d"])


if __name__ == "__main__":
    unittest.main()
