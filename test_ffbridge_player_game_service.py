import unittest
from datetime import date
from unittest.mock import Mock, patch

import requests

import ffbridge_player_game_service as games
import ffbridge_postmortem_create as create


def _ranking_row(team_id: int, score: float) -> dict:
    return {
        "sessionScore": score,
        "simultaneousId": 5802079,
        "team": {"id": team_id},
    }


def _http_error(status_code: int) -> requests.HTTPError:
    response = Mock(status_code=status_code)
    return requests.HTTPError(f"{status_code} upstream error", response=response)


class PlayerGameSummaryTests(unittest.TestCase):
    def test_club_code_resolves_only_latest_season_groups(self):
        common = {
            "club_id": "1599",
            "club_migration_id": "1634",
            "club_code": "5802079",
            "club_name": "Bridge Club Levallois Perret",
        }
        catalog = [
            {**common, "group_id": "8199"},
            {**common, "group_id": "14025"},
            {**common, "group_id": "21333"},
        ]
        details = {
            row["group_id"]: {
                **row,
                "season_id": season_id,
                "season_label": season_label,
            }
            for row, season_id, season_label in (
                (catalog[0], 36, "2024/2025"),
                (catalog[1], 37, "2025/2026"),
                (catalog[2], 38, "2026/2027"),
            )
        }

        with (
            patch.object(games, "_club_catalog", return_value=catalog),
            patch.object(
                games,
                "_direct_group",
                side_effect=lambda group_id: details[group_id],
            ),
        ):
            result = games.resolve_clubs(["5802079"])

        self.assertEqual([row["group_id"] for row in result], ["21333"])
        self.assertEqual(result[0]["season_label"], "2026/2027")

    def test_tied_pairs_take_the_place_that_ffbridge_gives_them(self):
        def place(team_id, *rows):
            return games._local_rank(
                [{"sessionScore": score, "rank": rank, "team": {"id": team}} for team, score, rank in rows], team_id
            )

        one_club = ((1, 60.0, 1), (2, 55.0, 2), (30, 55.0, 2), (4, 50.0, 4))
        self.assertEqual([place(team, *one_club) for team in (1, 2, 30, 4)], [1, 2, 2, 4])
        many_clubs = ((30, 55.0, 21), (2, 55.0, 20), (4, 50.0, 90))
        self.assertEqual([place(team, *many_clubs) for team in (2, 30, 4)], [1, 2, 3])
        two_lists = [
            {"sessionScore": score, "rank": rank, "orientation": direction, "team": {"id": team}}
            for team, score, rank, direction in (
                (1, 60.0, 1, "NS"), (2, 58.0, 1, "EW"), (3, 57.0, 2, "EW"), (4, 55.0, 3, "EW"), (5, 55.0, 2, "NS"),
            )
        ]
        self.assertEqual([games._local_rank(two_lists, team) for team in (1, 2, 3, 4, 5)], [1, 2, 3, 4, 4])
        in_imps = ((1, 0.0, 2), (2, -12.5, 3), (3, 8.0, 1), (4, None, None))
        self.assertEqual([place(team, *in_imps) for team in (3, 1, 2, 4)], [1, 2, 3, 4])
        self.assertIsNone(place(99, *in_imps))

    def test_formats_requested_rich_summary(self):
        candidate = {
            "session_id": "300900",
            "date": "2026-08-29",
            "raw_date": "2026-08-29T14:00:00+02:00",
            "session_label": "Atout Simultané",
            "moment": "A",
            "group_id": "21333",
            "club_code": "5802079",
            "club_name": "Bridge Club Levallois Perret",
            "scope": "specified_club",
        }
        ranking = {
            "rank": 16,
            "theoreticalRank": 90,
            "sessionScore": 57.8,
            "simultaneousId": 5802079,
            "orientation": "EW",
            "section": "A",
            "tableNumber": 8,
            "team": {
                "id": 99,
                "player1": {
                    "id": 101,
                    "migrationId": 201,
                    "ffbId": 301,
                    "firstName": "Christian",
                    "lastName": "JACOUPY",
                },
                "player2": {
                    "id": 246273,
                    "migrationId": 597539,
                    "ffbId": 9500754,
                    "firstName": "Robert",
                    "lastName": "SALITA",
                },
            },
        }
        full_ranking = [
            _ranking_row(1, 65),
            _ranking_row(2, 62),
            _ranking_row(3, 60),
            _ranking_row(99, 57.8),
            *[_ranking_row(team_id, 57 - team_id / 100) for team_id in range(4, 20)],
        ]
        resolved = create.ResolvedPlayer(
            "246273",
            "9500754",
            "Robert Salita",
            "597539",
        )

        with patch.object(
            games.create.mlBridgeFFLib,
            "get_session_ranking",
            return_value=full_ranking,
        ), patch.object(
            games,
            "_session_club_context",
            return_value={},
        ):
            result = games._game(candidate, ranking, resolved)

        self.assertEqual(result["local_rank"], 4)
        self.assertEqual(result["team_count"], 20)
        self.assertEqual(result["player_seat"], "West")
        self.assertEqual(result["partner_seat"], "East")
        self.assertEqual(
            result["summary"],
            "Atout Simultané — 29/08/2026 — Après-midi · 20 équipes · "
            "SALITA Robert finished 4th of 20 (G. 16, TH. 90) · "
            "Série A, table 8 · SALITA Robert West, JACOUPY Christian East · "
            "57,80 %",
        )

    def test_visitor_name_string_keeps_published_seats(self):
        candidate = {
            "session_id": "304735",
            "date": "2026-09-07",
            "raw_date": "2026-09-07T14:00:00+02:00",
            "session_label": "FESTIVAL DES SIMULTANÉS",
            "moment": "A",
            "group_id": "23165",
            "club_code": "5803081",
            "club_name": "Bridge Club De Bois Colombes",
            "scope": "simultaneous",
        }
        ranking = {
            "rank": 745,
            "theoreticalRank": 756,
            "sessionScore": 54.21,
            "simultaneousId": 5803081,
            "orientation": "NS",
            "section": "A",
            "tableNumber": 7,
            "team": {
                "id": 15223755,
                "player1": "MADAR .",
                "player2": {
                    "id": 100544,
                    "migrationId": 240070,
                    "ffbId": 2583335,
                    "firstName": "Juliette",
                    "lastName": "SYMCHOWICZ",
                },
            },
        }
        resolved = create.ResolvedPlayer(
            "100544",
            "2583335",
            "100544",
            "240070",
        )
        with patch.object(
            games.create.mlBridgeFFLib,
            "get_session_ranking",
            return_value=[ranking],
        ), patch.object(
            games,
            "_session_club_context",
            return_value={},
        ):
            result = games._game(candidate, ranking, resolved)

        self.assertEqual(result["player_seat"], "South")
        self.assertEqual(result["partner_seat"], "North")
        self.assertEqual(result["partner_name"], "MADAR .")
        self.assertIn("SYMCHOWICZ Juliette South, MADAR . North", result["summary"])

    def test_player_is_mandatory(self):
        with self.assertRaisesRegex(ValueError, "player is required"):
            games.last_game("")

    def test_last_game_uses_today_index_without_lancelot(self):
        resolved = create.ResolvedPlayer(
            "246273", "9500754", "SALITA", "597539"
        )
        baseline = {
            "session_id": "304735",
            "date": date.today().isoformat(),
            "session_label": "Festival",
            "club": "Bridge Club Levallois Perret",
        }
        with (
            patch.object(
                games.create,
                "resolve_player_from_index_query",
                return_value=(resolved, "SALITA Robert"),
            ),
            patch.object(games, "_indexed_baseline", return_value=baseline),
            patch.object(games, "_lookup") as lookup,
        ):
            result = games.last_game("SALITA")

        lookup.assert_not_called()
        self.assertEqual(result["player_id"], "246273")
        self.assertEqual(result["game"]["session_id"], "304735")
        self.assertEqual(result["game"]["scope"], "simultaneous_index")
        self.assertEqual(result["coverage"], "indexed simultaneous sessions")

    def test_last_game_stale_index_uses_live_resolved_player(self):
        resolved = create.ResolvedPlayer(
            "246273", "9500754", "SALITA", "597539"
        )
        baseline = {"session_id": "1", "date": "2026-09-01"}
        live = {"player_id": "246273", "found": True, "game": {"session_id": "9"}}
        with (
            patch.object(
                games.create,
                "resolve_player_from_index_query",
                return_value=(resolved, "SALITA Robert"),
            ),
            patch.object(games, "_indexed_baseline", return_value=baseline),
            patch.object(games, "_lookup", return_value=live) as lookup,
        ):
            result = games.last_game("SALITA")

        lookup.assert_called_once()
        self.assertEqual(lookup.call_args.kwargs["resolved"], resolved)
        self.assertEqual(result["game"]["session_id"], "9")

    def test_last_game_with_clubs_skips_index_short_circuit(self):
        with (
            patch.object(games.create, "resolve_player_from_index_query") as index_resolve,
            patch.object(games, "_lookup", return_value={"found": False}) as lookup,
        ):
            games.last_game("SALITA", clubs=["5802079"])

        index_resolve.assert_not_called()
        lookup.assert_called_once()

    def test_simultaneous_sessions_cache_avoids_repeat_fetches(self):
        games._clear_simultaneous_page_cache()
        response = {
            "items": [{"id": 1, "date": "2026-09-09T14:00:00+02:00", "label": "X"}],
            "pagination": {"has_next_page": False},
        }
        series_count = len(games.create.mlBridgeFFLib.LANCELOT_TO_MIGRATION)
        with patch.object(
            games.create.mlBridgeFFLib,
            "get_simultaneous_sessions_page",
            return_value=response,
        ) as fetch:
            first = games._simultaneous_sessions("2026-09-09", "2026-09-09")
            second = games._simultaneous_sessions("2026-09-09", "2026-09-09")
        self.assertEqual(fetch.call_count, series_count)
        self.assertEqual(len(first), 1)
        self.assertEqual(len(second), 1)

    def test_played_today_returns_boolean_and_rich_game(self):
        auth = create.LancelotAuth("token", "246273", "9500754", "597539")
        resolved = create.ResolvedPlayer(
            "246273",
            "9500754",
            "Robert Salita",
            "597539",
        )
        candidate = {"session_id": "300900", "date": "2026-08-29"}
        game = {"summary": "summary", "player_name": "SALITA Robert"}
        with (
            patch.object(games.create, "ensure_lancelot_auth", return_value=auth),
            patch.object(
                games.create,
                "resolve_player_query",
                return_value=(resolved, "Robert Salita"),
            ),
            patch.object(games, "_candidate_sessions", return_value=[candidate]),
            patch.object(games, "_personal_ranking", return_value={"rank": 1}),
            patch.object(games, "_game", return_value=game),
        ):
            result = games.played_today("Robert Salita")

        self.assertTrue(result["played"])
        self.assertTrue(result["coverage_complete"])
        self.assertEqual(result["club_errors"], [])
        self.assertEqual(result["summary"], "summary")
        self.assertEqual(result["games"], [game])

    def test_group_sessions_retries_without_result_status_context(self):
        club = {
            "group_id": "14025",
            "club_code": "5802079",
            "club_name": "Bridge Club Levallois Perret",
        }
        rows = [
            {
                "date": "2026-08-29T14:00:00+02:00",
                "session": {"id": 300900, "label": "Club game"},
            }
        ]
        with patch.object(
            games.create.mlBridgeFFLib,
            "lancelot_get",
            side_effect=[_http_error(500), rows],
        ) as lancelot_get:
            result = games._club_sessions([club], errors=[])

        self.assertEqual([row["session_id"] for row in result], ["300900"])
        self.assertEqual(lancelot_get.call_count, 2)
        self.assertNotIn("params", lancelot_get.call_args.kwargs)

    def test_one_failed_club_does_not_poison_other_clubs(self):
        bad = {
            "group_id": "14025",
            "club_code": "5802079",
            "club_name": "Bridge Club Levallois Perret",
        }
        good = {
            "group_id": "21333",
            "club_code": "5000001",
            "club_name": "Other Club",
        }
        good_rows = [
            {
                "date": "2026-08-29T14:00:00+02:00",
                "session": {
                    "id": 300901,
                    "label": "Other game",
                    "hasResult": True,
                },
            }
        ]

        def fetch(path, params=None):
            if "14025" in path:
                raise _http_error(500)
            return good_rows

        errors = []
        with patch.object(
            games.create.mlBridgeFFLib, "lancelot_get", side_effect=fetch
        ):
            result = games._club_sessions([bad, good], errors=errors)

        self.assertEqual([row["session_id"] for row in result], ["300901"])
        self.assertEqual(errors[0]["error"], "upstream_group_sessions_error")
        self.assertEqual(errors[0]["club_code"], "5802079")
        self.assertEqual(errors[0]["group_id"], "14025")
        self.assertEqual(errors[0]["http_status"], 500)

    def test_played_today_reports_incomplete_club_coverage(self):
        auth = create.LancelotAuth("token", "246273", "9500754", "597539")
        resolved = create.ResolvedPlayer(
            "246273", "9500754", "Robert Salita", "597539"
        )

        def candidates(*args, **kwargs):
            kwargs["club_errors"].append(
                {
                    "error": "upstream_group_sessions_error",
                    "club_code": "5802079",
                    "group_id": "14025",
                    "http_status": 500,
                }
            )
            return []

        with (
            patch.object(games.create, "ensure_lancelot_auth", return_value=auth),
            patch.object(
                games.create,
                "resolve_player_query",
                return_value=(resolved, "Robert Salita"),
            ),
            patch.object(games, "_candidate_sessions", side_effect=candidates),
        ):
            result = games.played_today("597539", ["5802079"])

        self.assertFalse(result["played"])
        self.assertFalse(result["coverage_complete"])
        self.assertEqual(result["club_errors"][0]["group_id"], "14025")


if __name__ == "__main__":
    unittest.main()
